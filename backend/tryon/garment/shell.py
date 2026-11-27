"""Garment shells: cloth surfaces that follow every body.

A shell is cut out of surfaces that already deform with the body: the skin
(torso and arms for tops, bodices and kurtas; hips and legs for trousers, shorts and
underwear) and MakeHuman's `helper-skirt` tube (for skirts, dresses, peplums and kurtas). Every shell vertex is a fixed linear combination of model
vertices, so a sparse matrix A turns any body into the garment's base surface:

    P = A V(w)                (and the GPU morph targets of the shell are A Delta_k)

Cutting. Sleeve ends, hems and necklines are the zero iso-line of a scalar field
f on the mesh (f > 0 is cut away). Triangles that cross f = 0 are clipped along it,
so the cut edges are smooth curves rather than the mesh's quad staircase; a new
vertex on edge (a, b) is (1 - t) V_a + t V_b with t = f_a / (f_a - f_b). The fields
are evaluated once on a canonical body; afterwards the cut stays at the same
anatomical place on every body, as a real seam does.

Placing on a body (place()):
  1. offset along the surface normals by the ease (and an A-line flare on skirts);
  2. drape, per group (the torso, the hips, each leg, the skirt): tension, hang, and
     the silhouette profile read off the photo (`radial`, see process.py), which
     flares or narrows each horizontal slice of cloth about its centre;
  3. Taubin smoothing (a shrink-free low-pass filter), so the cloth bridges concave
     regions (cleavage, navel, spine groove) instead of following every dent;
  4. push-out: any cloth vertex closer to the skin than a clearance is moved out
     along the skin normal; then the reverse test, skin points in front of the cloth
     surface push the nearest cloth vertices out (no skin poking through). Garments
     worn underneath (`under`, e.g. trousers under a kurta) are treated like skin.

A garment's size (sizing.py) enters as `girth`: each horizontal slice of cloth is
scaled by chart girth / body girth at its height.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.spatial import cKDTree

from ..body_model import BodyModel, ShapeParams, vertex_normals
from ..measure import convex_hull_2d

ARM_BONES = ("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
HEAD_BONES = ("neck", "head", "jaw", "eye", "oculi", "oris", "levator", "orbicularis", "risorius",
              "temporalis", "tongue", "special")
LEG_BONES = ("upperleg", "lowerleg", "foot", "toe")
KINDS = ("tshirt", "tanktop", "shirt", "peplum", "kurta", "dress",              # garments from photos
         "skirt", "shorts", "pants", "straight_pants", "palazzo")
UNDERWEAR = ("bra", "briefs")                                                  # built in, plain fabric
TOPS = ("tshirt", "tanktop", "shirt", "peplum", "kurta", "dress", "bra")
BOTTOMS = ("shorts", "pants", "straight_pants", "palazzo", "briefs")
WITH_SKIRT = ("dress", "peplum", "kurta", "skirt")         # use the helper-skirt tube
BODY, SKIRT = 0, 1                       # shell parts


@dataclass(frozen=True)
class Cut:
    """How a garment is cut. Lengths are fractions between body joints/landmarks, so they scale."""

    kind: str = "tshirt"
    sleeve: float = 0.22       # sleeve end: fraction of the shoulder -> wrist distance (0 = sleeveless)
    top_hem: float = 0.7       # tops: hem between the natural waist (0) and the crotch (1)
    skirt_length: float = 0.55  # skirts and dresses: hem between the skirt's top (0) and the ankle (1)
    leg: float = 0.95          # trousers and shorts: leg hem as a fraction of the hip joint -> ankle distance
    neckline: str = "crew"     # crew | scoop | v | strapless
    ease: float = 1.2          # cm between skin and cloth
    flare: float = 3.0         # cm of extra width at a skirt's hem (A-line)
    tension: float = 0.85      # 0 = cloth follows every dent, 1 = spans each horizontal slice's convex hull
    looseness: float = 0.4     # below the bust: 0 = follows the waist in, 1 = hangs straight down
    puff: float = 0.0          # sleeves: 0 = follow the arm, 1 = full puff (widest halfway, gathered at both ends)
    bell: float = 0.0          # sleeves: 0 = follow the arm, 1 = full bell (widening towards the cuff)
    taper: float = 0.05        # trouser legs: how fast they narrow below the thigh (cm per cm of drop; < 0 flares)
    taper_below_knee: float | None = None   # ... and below the knee (None: the same; ~0: a straight cut)
    fit: str = "regular"       # tops: fitted | regular | loose | oversized (see FITS)
    seam: float = 0.0          # peplum: where the flared piece starts, waist (0) -> crotch (1) (a drop waist)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


DEFAULT_CUTS = {
    "tshirt": Cut("tshirt", sleeve=0.22, top_hem=0.72, neckline="crew", ease=1.5, tension=0.9, looseness=0.5),
    "shirt": Cut("shirt", sleeve=0.92, top_hem=0.75, neckline="crew", ease=1.8, tension=0.9, looseness=0.6),
    "dress": Cut("dress", sleeve=0.0, neckline="scoop", ease=1.0, skirt_length=0.55, flare=5.0, tension=0.85,
                 looseness=0.15),
    "tanktop": Cut("tanktop", sleeve=0.0, top_hem=0.65, neckline="scoop", ease=1.2, tension=0.9, looseness=0.05),
    "skirt": Cut("skirt", skirt_length=0.5, ease=1.0, flare=4.0),
    "shorts": Cut("shorts", leg=0.3, ease=1.2, tension=0.8, looseness=0.4, taper=0.05),
    "pants": Cut("pants", leg=0.97, ease=1.0, tension=0.8, looseness=0.45, taper=0.075),
    # wide legs hanging straight from the hips and flaring a little towards the ankle (negative taper)
    "palazzo": Cut("palazzo", leg=0.95, ease=1.5, tension=0.8, looseness=0.45, taper=-0.12),
    # narrowing from the thigh to the knee, then falling straight to the hem
    "straight_pants": Cut("straight_pants", leg=0.97, ease=1.0, tension=0.8, looseness=0.45, taper=0.07,
                          taper_below_knee=0.005),
    # a fitted bodice to the waist and a short flared skirt piece (the peplum) below it
    "peplum": Cut("peplum", sleeve=0.22, neckline="scoop", skirt_length=0.12, flare=7.0, ease=1.0, tension=0.9,
                  looseness=0.1),
    # underwear: thin, smooth (full tension bridges the cleavage), close to the skin
    "bra": Cut("bra", sleeve=0.0, ease=0.25, tension=1.0, looseness=0.0),
    "briefs": Cut("briefs", leg=0.1, ease=0.2, tension=0.6, looseness=0.0),
    "kurta": Cut("kurta", sleeve=0.85, neckline="v", skirt_length=0.55, flare=1.5, ease=1.8, tension=0.9,
                 looseness=0.8),
}
# How a top fits: (extra ease in cm, looseness below the bust or None = the cut's). Fitted cloth follows the
# waist in; loose cloth hangs from the bust; oversized cloth has more room still and falls straight. Extra
# room goes along the surface, sleeves included (scaling the body alone tore it from the sleeves), and fades
# in from the neckline to the bust, so the neck opening stays where it is.
FITS = {"fitted": (-0.6, 0.0), "regular": (0.0, None), "loose": (1.5, 0.85), "oversized": (3.0, 1.0)}
SLICE_DM = 0.15                          # height of the horizontal slices used for tension and hang
ANGLES = 96                              # angular resolution of the hang envelope

CLEARANCE_DM = 0.04                      # cloth stays at least 4 mm off the skin
UNDER_CLEARANCE_DM = 0.08                # ... and 8 mm off a garment worn underneath
PUFF_GAIN = 1.2                          # a full puff sleeve is 2.2 x as far from the arm halfway down
BELL_GAIN = 2.0                          # a full bell sleeve is 3 x as far from the arm at the cuff
LEG_GAP_DM = 0.1                         # trouser legs keep 1 cm apart between the legs (5 mm each side)
SKIRT_HANG_FLARE = 0.12                  # a widened skirt falling from its widest point still flares (dm per dm)
CROTCH_FADE_DM = 1.2                     # in front, over this height above the crotch, trousers follow the body
OUTLINE_BIN = np.radians(3)              # layering above the crotch: the outline of what is under, by angle
OUTLINE_GAP = np.radians(60)             # ... unless it has a gap this wide (part of a ring): then its hull
SKIRT_DEPTH = 0.3                        # a skirt widens front and back by this much of its widening at the sides
CLINGS = ("tanktop",)                    # knit tops that cling to the body rather than hang from the chest
ROUND_FULL = 1.0                         # flared by this much (silhouette scale - 1), a skirt hangs centred
CENTRE_DROP_DM = 3.0                     # under its waist (_CentreLine), fully from 30 cm below it; less flared,
                                         # it follows the body's line more (a close A-line clears the seat)
LEG_SIZE_FADE_DM = 3.0                   # a size's extra hip room fades out over 30 cm down the trouser leg
CONFINE_DM = 0.1                         # a bottom under a top keeps 1 cm inside the top worn alone ...
CONFINE_BLEND_DM = 0.4                   # ... fading out over 4 cm below the top's hem
CONFINE_REACH_DM = 0.4                   # cloth within 4 cm of the top's surface is checked against it ...
CONFINE_STEP_DM = 0.15                   # ... and moves in at most 1.5 cm per pass
NECKLINES = {"crew": (0.25, 0.75, 0.10, "round"), "scoop": (1.1, 1.05, 0.25, "round"),
             "v": (1.5, 0.8, 0.2, "v")}  # front depth, half width, back depth (dm), shape
STRAPLESS_ABOVE_BUST_DM = 0.5            # a strapless bodice ends straight across, 5 cm above the bust line


@dataclass
class Shell:
    cut: Cut
    A: csr_matrix               # (G, N) shell vertex = A @ model vertices
    triangles: np.ndarray       # (T, 3)
    part: np.ndarray            # (G,) BODY or SKIRT
    boundary: np.ndarray        # (G,) bool: on a cut edge or an open end
    skirt_s: np.ndarray         # (G,) 0 at the skirt's top .. 1 at its hem (0 elsewhere)
    covered: np.ndarray         # (n_body,) bool: skin at least 1 cm inside the body part's cut
    own: np.ndarray             # (n_body,) the cloth vertex copied from each skin vertex, or -1
    groups: list[tuple[np.ndarray, str]]   # draped slice by slice: (vertices, "torso" | "hips" | "leg" | "skirt")
    radial: np.ndarray = None   # (G,) silhouette scale about each slice's centre (1 = as cut)
    sleeve_t: np.ndarray = None  # (G,) 0 at the shoulder .. 1 at the cuff, on the sleeves
    sleeve_w: np.ndarray = None  # (G,) how much of a sleeve each vertex is (0 on the torso, 1 down the arm)
    _smoother: csr_matrix = field(repr=False, default=None)

    def __post_init__(self):
        if self.radial is None:
            self.radial = np.ones(self.n)
        if self.sleeve_t is None:
            self.sleeve_t = np.zeros(self.n)
            self.sleeve_w = np.zeros(self.n)

    @property
    def n(self) -> int:
        return self.A.shape[0]

    # ---------------------------------------------------------------- placing on a body
    def place(self, model: BodyModel, V: np.ndarray, smooth_iters: int = 12, pushes: int = 3,
              girth: tuple[np.ndarray, np.ndarray] | None = None,
              under: list[tuple[np.ndarray, np.ndarray]] | None = None,
              inside: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """Shell vertex positions (G, 3), decimetres, for the deformed body V (full vertex array).

        girth: (heights, scales) from sizing.girth_scale; under: (positions, normals) of garments
        worn underneath, which the cloth must clear like skin; inside: (positions, normals) of the body
        cloth of a top worn over this garment (draped alone, decimetres): where the top is tighter than
        this garment hangs
        (trousers under a kurta), this garment is gathered in to fit inside it, so the top keeps its own
        shape; elsewhere, and below the top's hem, it hangs as it would on its own."""
        normals = np.zeros_like(V)
        normals[: model.n_body] = vertex_normals(V, model.groups["body"].faces)[: model.n_body]
        skirt_ids = np.unique(model.groups["helper-skirt"].faces)
        normals[skirt_ids] = vertex_normals(V, model.groups["helper-skirt"].faces)[skirt_ids]

        P = self.A @ V
        N = self.A @ normals
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        fit_ease, fit_loose = FITS.get(self.cut.fit, FITS["regular"])
        offset = np.full(self.n, self.cut.ease * 0.1)
        if fit_ease:
            neck_y, bust_y0 = model.joint(V, "neck01____head")[1], V[model.landmarks["bust"], 1]
            fade = 1.0 if fit_ease < 0 else np.clip((neck_y - P[:, 1]) / (neck_y - bust_y0), 0, 1)
            offset = np.maximum(offset + fit_ease * 0.1 * fade, 0.02)
        sk = self.part == SKIRT
        offset[sk] += self.cut.flare * 0.1 * self.skirt_s[sk] ** 1.5
        # Skirts widen horizontally (gravity), tops along the surface normal.
        horiz = N.copy()
        horiz[:, 1] = 0.0
        horiz /= np.linalg.norm(horiz, axis=1, keepdims=True) + 1e-12
        G = P + offset[:, None] * np.where(sk[:, None], horiz, N)

        skin = V[: model.n_body]
        skin_n = normals[: model.n_body]
        tree = cKDTree(skin)
        bust_y = V[model.landmarks["bust"], 1]
        scale = np.ones(self.n) if girth is None else np.interp(G[:, 1], *girth)
        crotch_y = V[model.landmarks["crotch"], 1]
        x_mid = V[model.landmarks["crotch"], 0]
        knee_y = (model.joint(V, "lowerleg01.L____head")[1] + model.joint(V, "lowerleg01.R____head")[1]) / 2
        has_skirt = any(m == "skirt" for _, m in self.groups)
        centre = self._centre_line(model, V, G) if has_skirt else None
        for idx, mode in self.groups:
            if mode == "skirt":      # already flared; only the silhouette profile
                # (where the photo widens it, it hangs from its widest slice, and keeps flaring below it:
                # falling straight, a gown's back dropped as a column under the seat, a bustle from the side)
                G = self._drape(G, idx, np.inf, tension=0.0, looseness=0.0, scale=scale, scale_first=True,
                                taper=-SKIRT_HANG_FLARE, centre=centre)
            elif mode == "leg":      # a trouser leg falls from the thigh, narrowing at most by `taper`
                # a bigger size has more room at the hips; down the leg it fades out (the leg's own cut)
                fade = np.clip(1 - (crotch_y - G[:, 1]) / LEG_SIZE_FADE_DM, 0, 1)
                G = self._drape(G, idx, np.inf, follow_axis=True, scale=1 + (scale - 1) * fade,
                                looseness=1.0 if self.cut.looseness > 0 else 0.0, taper=self.cut.taper,
                                taper_low=self.cut.taper_below_knee, knee_y=knee_y)
            elif mode == "torso":    # torso cloth hangs from the bust, as loosely as the fit says
                # (a dress's bodice flares below the waist with its skirt: round, see _drape)
                G = self._drape(G, idx, bust_y, scale=scale, looseness=fit_loose, round_flare=has_skirt,
                                cling=self.cut.kind in CLINGS,
                                centre=centre)
            else:                    # the hips hang from the waistband (but not into the crotch, see _drape)
                G = self._drape(G, idx, np.inf, scale=scale, crotch_y=crotch_y)
        G = self._part_legs(G, x_mid)
        if (self.cut.puff > 0 or self.cut.bell > 0) and self.sleeve_w.any():
            G = self._shape_sleeves(model, V, G)
        confine = None
        if inside is not None and len(inside[0]):
            hanging = np.zeros(self.n, bool)            # skirts and trouser legs (not a waistband)
            for idx, mode in self.groups:
                hanging[idx] |= mode in ("skirt", "leg")
            confine = _Confinement(*inside)
            G = confine(confine.carry_down(G, hanging))
        layers = [(P_u, N_u, cKDTree(P_u)) for P_u, N_u in (under or [])]
        inner = np.concatenate([P_u for P_u, _, _ in layers]) if layers else None
        if layers:
            G = self._enclose(G, inner, UNDER_CLEARANCE_DM, x_mid)
            pushes += 3                          # two layers of cloth need a few more rounds to settle
        G = self._taubin(G, smooth_iters)

        def clear(G: np.ndarray) -> np.ndarray:
            if confine is not None:              # inside the top over it, but never inside the skin
                G = confine(G)
            G = self._part_legs(G, x_mid)
            G = _push_out(G, skin, skin_n, tree, CLEARANCE_DM)
            if layers:                           # the slice must enclose what is worn underneath ...
                G = self._enclose(G, inner, UNDER_CLEARANCE_DM, x_mid)
                own_n = triangle_normals(G, self.triangles)
                for P_u, N_u, tree_u in layers:  # ... and small residuals are pushed locally
                    G = _push_out_layer(G, own_n, P_u, N_u, tree_u, UNDER_CLEARANCE_DM, reach=0.4, step=0.12)
            return G

        for _ in range(pushes):
            G = self._push_skin_in(clear(G), skin, skin_n)
            G = self._taubin(G, 1)
        if pushes:
            G = self._push_skin_in(clear(G), skin, skin_n)
        if confine is not None:
            # Where the top hides it, fitting inside the top wins over clearing the skin: a fitted top
            # leaves less room than two layers of cloth need, and this way only the top's own drape is
            # seen (the hidden bottom may graze the skin, which nobody sees).
            G = confine(G, covered_only=True)
        return self._part_legs(G, x_mid)

    def _centre_line(self, model: BodyModel, V: np.ndarray, G: np.ndarray) -> "_CentreLine":
        """Where a flared skirt widens from and hangs under (see _CentreLine): the body's middle at each
        height, and the vertical line through the middle of the body at the natural waist for a dress
        (its flare starts there), of the skirt's waistband for a skirt. The weight grows with how far
        the photo flares the skirt (its largest silhouette scale, full at 1 + ROUND_FULL): a bigger
        size of a plain dress keeps the body's line."""
        skin = V[: model.n_body]
        skin = skin[model.bone_weight(ARM_BONES)[: model.n_body] < 0.5]
        heights = np.arange(skin[:, 1].min() + 0.25, skin[:, 1].max(), 0.25)
        mids = []
        for h in heights:                        # 10 cm windows: whole rings of the body
            ring = skin[np.abs(skin[:, 1] - h) < 0.5]
            mids.append((ring.min(axis=0) + ring.max(axis=0))[[0, 2]] / 2)
        mids = np.array(mids)
        skirt = np.concatenate([idx for idx, m in self.groups if m == "skirt"])
        if any(m == "torso" for _, m in self.groups):
            top = V[model.landmarks["waist"], 1]
        else:
            top = G[skirt, 1].max()
        axis = np.array([np.interp(top, heights, mids[:, 0]), np.interp(top, heights, mids[:, 1])])
        weight = float(np.clip((self.radial[skirt].max() - 1.0) / ROUND_FULL, 0.0, 1.0))
        return _CentreLine(heights, mids, axis, top, weight)

    def _part_legs(self, G: np.ndarray, x_mid: float) -> np.ndarray:
        """Each trouser leg stays on its own side of the body's midline (LEG_GAP_DM apart): hanging from
        the thigh, the inner sides of two legs would otherwise meet and cross between the thighs."""
        legs = [idx for idx, mode in self.groups if mode == "leg"]
        if not legs:
            return G
        G = G.copy()
        for idx in legs:
            side = np.sign(G[idx, 0].mean() - x_mid)
            G[idx, 0] = x_mid + side * np.maximum(side * (G[idx, 0] - x_mid), LEG_GAP_DM / 2)
        return G

    def _shape_sleeves(self, model: BodyModel, V: np.ndarray, G: np.ndarray) -> np.ndarray:
        """Puff and bell sleeves: each sleeve vertex's distance from the arm's axis (shoulder -> wrist) is
        scaled by 1 + puff * PUFF_GAIN * sin(pi t) + bell * BELL_GAIN * t^2 (t = 0 at the shoulder, 1 at the
        cuff), faded in from the armhole by sleeve_w so the sleeve still joins the bodice smoothly."""
        G = G.copy()
        t = self.sleeve_t
        f = 1 + self.sleeve_w * (self.cut.puff * PUFF_GAIN * np.sin(np.pi * t) + self.cut.bell * BELL_GAIN * t * t)
        for side in "LR":
            S = model.joint(V, f"upperarm01.{side}____head")
            W = model.joint(V, f"wrist.{side}____head")
            axis = (W - S) / np.linalg.norm(W - S)
            idx = np.flatnonzero((self.sleeve_w > 0) & (np.sign(G[:, 0]) == np.sign(S[0])))
            on_axis = S + np.outer((G[idx] - S) @ axis, axis)
            G[idx] = on_axis + (G[idx] - on_axis) * f[idx, None]
        return G

    def _drape(self, G: np.ndarray, idx: np.ndarray, hang_below: float, tension: float | None = None,
               looseness: float | None = None, follow_axis: bool = False,
               scale: np.ndarray | None = None, taper: float = 0.0,
               taper_low: float | None = None,
               knee_y: float = -np.inf, scale_first: bool = False, round_flare: bool = False,
               centre: "_CentreLine | None" = None, crotch_y: float | None = None,
               cling: bool = False) -> np.ndarray:
        """Tension, hang and silhouette of one group of cloth, slice by horizontal slice (x-z sections).

        Tension: cloth under tension spans concave dips like a tape measure does, so each vertex
        moves towards the convex hull of its slice, along the ray from the slice centre.
        Hang: below `hang_below` (the bust for tops), cloth falls from what is above it. An
        envelope of hull radii around a fixed vertical axis is carried down the slices, and each
        vertex moves out towards it by `looseness`. A leg slants, so with `follow_axis` the radii are
        taken about each slice's own centre (the leg's centre line) instead. With `taper` the envelope
        may shrink by that much per unit of drop: a trouser leg falls as a tube narrowing smoothly from
        the thigh, touching the calf only where the cut is tighter (following the body partway instead
        would trace the calf's bulge and the ankle's dip, exaggerated by the ease: swollen calves).
        Below `knee_y` the taper is `taper_low` if given (a straight cut: narrowing to the knee only).
        Silhouette and size: finally each vertex's distance from its slice centre is scaled by
        `radial` (the photo's width profile over the shell's, e.g. the flare of a peplum) and by
        `scale` (the size's girth over the body's at that height). With `scale_first` (skirts) they
        are applied before the hang instead, so what hangs below a widened slice falls from its widened
        outline: scaled afterwards, a gown's hips widened by 1.7 stuck out over the cloth below them
        (widened less, as the skirt's own flare already widens it), a gourd in side view. Skirts widen
        round (_widen_round). So does the bodice of a dress with `round_flare`, where the flare starts at
        the waist above the skirt piece; widening does not make it hang from the bust there (that stuck
        its hem out over the skirt as a ledge). `centre` gives the middle the slices widen from and the
        line they hang under. Knit that `cling`s (a singlet) hangs only as loosely as its cut says, however the
        photo widens it. With `crotch_y` (the hips of trousers and briefs), the front of the cloth
        neither spans nor hangs over the last CROTCH_FADE_DM above the crotch but follows the body: spanned
        from thigh to thigh and hung from the belly, it stood 6-7 cm in front of the body there, a pouch
        that looked like male anatomy on a woman.
        """
        tension = self.cut.tension if tension is None else tension
        looseness = self.cut.looseness if looseness is None else looseness
        G = G.copy()
        if len(idx) == 0:
            return G
        y = G[idx, 1]
        bins = np.floor((y.max() - y) / SLICE_DM).astype(int)          # 0 = top slice
        axis = G[idx][:, [0, 2]].mean(axis=0)
        angles = np.linspace(-np.pi, np.pi, ANGLES, endpoint=False)
        rays = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        envelope = np.zeros(ANGLES)
        last_y = None                            # height of the last slice that hung (the envelope's)
        for b in range(bins.max() + 1):
            s = idx[bins == b]
            if len(s) < 6:
                continue
            xz = G[s][:, [0, 2]]
            hull = convex_hull_2d(xz)
            keep = np.ones(len(s))               # how much tension and hang act on each vertex
            if crotch_y is not None:
                u = float(np.clip((G[s, 1].mean() - crotch_y) / CROTCH_FADE_DM, 0.0, 1.0))
                if u < 1:                        # the front (and only the front: the seat still spans)
                    d0 = xz - xz.mean(axis=0)
                    front = np.clip(d0[:, 1] / (np.linalg.norm(d0, axis=1) + 1e-12), 0.0, 1.0)
                    keep = 1.0 - (1.0 - u * u * (3 - 2 * u)) * front ** 2
            if tension > 0:
                c = xz.mean(axis=0)
                d = xz - c
                r = np.linalg.norm(d, axis=1) + 1e-12
                target = hull_radius(hull, c, d / r[:, None])
                xz = c + d / r[:, None] * (r + tension * keep * (target - r))[:, None]
            k = self.radial[s] * (1.0 if scale is None else scale[s])
            y_mid = G[s, 1].mean()
            if scale_first:
                xz = _widen_round(xz, k, centre, y_mid)
            # cloth the silhouette flares (a peplum) hangs freely, like a skirt
            loose = (np.full(len(s), float(looseness)) if round_flare or cling
                     else np.maximum(looseness, np.clip((self.radial[s] - 1.0) / 0.15, 0.0, 1.0))) * keep
            if loose.max() > 0 and G[s, 1].mean() < hang_below:
                hull = convex_hull_2d(xz)
                if follow_axis:                  # the outline's area centroid: vertices crowding one side
                    axis = polygon_centroid(hull)    # would shift a vertex mean and bulge the ring

                rate = taper if taper_low is None or G[s, 1].mean() > knee_y else taper_low
                # by the height actually dropped: slices with too few vertices are skipped (a skirt's
                # rings are ~3 cm apart, every other 1.5 cm slice is empty), which halved the rate there
                y_now = G[s, 1].mean()
                envelope = envelope - rate * (SLICE_DM if last_y is None else last_y - y_now)
                last_y = y_now
                if _inside_convex(hull, axis):   # a partial slice (the waistband over a belly) has no radii
                    envelope = np.maximum(envelope, hull_radius(hull, axis, rays))
                d = xz - axis
                r = np.linalg.norm(d, axis=1) + 1e-12
                theta = np.arctan2(d[:, 1], d[:, 0])
                hang = np.interp(theta, angles, envelope, period=2 * np.pi)
                xz = axis + d / r[:, None] * (r + loose * np.maximum(hang - r, 0))[:, None]
            if round_flare:
                xz = _widen_round(xz, k, centre, y_mid)
            elif not scale_first:
                c = xz.mean(axis=0)
                xz = c + (xz - c) * k[:, None]
            G[s, 0], G[s, 2] = xz[:, 0], xz[:, 1]
        return G

    def _enclose(self, G: np.ndarray, inner: np.ndarray, clearance: float, x_mid: float = 0.0) -> np.ndarray:
        """Layering, slice by slice: in every horizontal slice of draped cloth, each vertex moves out
        along its ray from the centre of the garment worn underneath until it lies `clearance` outside
        that garment's convex hull at that height. Moving whole slices radially keeps the cloth smooth,
        where pushing single vertices of a coarse tube made spikes. The rays start at the centroid of
        the inner garment's outline: a skirt tube's rings are ~3 cm apart, so some slices of it hold only
        an arc of vertices, whose own mean lies at the front and would send the rays sideways.

        Trousers follow what is under them closer. Above the crotch ("hips") they clear its outline
        (_outline_radius), not its hull: the hull of briefs spans the dip between the thighs,
        and trousers pushed out to it made a pouch at the crotch. A trouser leg clears only what is on
        its own side of the body's midline `x_mid` (the hull of both legs of the briefs spans the gap
        between them)."""
        G = G.copy()
        for idx, mode in self.groups:
            if len(idx) == 0:
                continue
            y = G[idx, 1]
            bins = np.floor((y.max() - y) / SLICE_DM).astype(int)
            for b in range(bins.max() + 1):
                s = idx[bins == b]
                if len(s) < 6:
                    continue
                y_mid = G[s, 1].mean()
                band = inner[np.abs(inner[:, 1] - y_mid) < SLICE_DM][:, [0, 2]]
                xz = G[s][:, [0, 2]]
                if mode == "leg":
                    band = band[np.sign(band[:, 0] - x_mid) == np.sign(xz[:, 0].mean() - x_mid)]
                if len(band) < 6:
                    continue
                hull = convex_hull_2d(band)
                c = polygon_centroid(hull)
                d = xz - c
                r = np.linalg.norm(d, axis=1) + 1e-12
                need = hull_radius(hull, c, d / r[:, None])
                if mode == "hips":
                    need = _outline_radius(band, c, d, need)
                xz = c + d / r[:, None] * np.maximum(r, need + clearance)[:, None]
                G[s, 0], G[s, 2] = xz[:, 0], xz[:, 1]
        return G

    def _taubin(self, G: np.ndarray, iters: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
        """Taubin lambda/mu smoothing: a shrink step then an inflate step, i.e. a low-pass filter
        without the volume loss of plain Laplacian smoothing. Boundary vertices are smoothed only
        along the boundary curve, so hems stay smooth but do not pull inwards."""
        if self._smoother is None:
            self._smoother = _umbrella_operator(self.triangles, self.n, self.boundary)
        for _ in range(iters):
            G = G + lam * (self._smoother @ G - G)
            G = G + mu * (self._smoother @ G - G)
        return G

    def _push_skin_in(self, G: np.ndarray, skin: np.ndarray, skin_n: np.ndarray) -> np.ndarray:
        """Skin lying in front of the cloth pushes the responsible cloth vertex out past it."""
        _, cloth, depth, direction = poke_through(self, G, skin, skin_n)
        G = G.copy()
        np.add.at(G, cloth, (depth + CLEARANCE_DM)[:, None] * direction)
        return G

    def canonical(self, model: BodyModel) -> np.ndarray:
        return self.place(model, model.vertices(ShapeParams(0.5)))


class _Confinement:
    """Keeps cloth inside a top worn over it (the top's body cloth draped alone, `outer`, decimetres).

    The top is cut into horizontal slices; in each, the cloth vertices at that height that lie
    outside the top's convex hull shrunk by CONFINE_DM move in along their ray from the slice
    centre; as the top clears whatever lies within one slice of each of its slices, cloth is checked
    against the top's slices at, above and below its height. Cloth with room to spare is left alone,
    so the bottom keeps its own drape. Below the top's hem the hem slices keep applying for one slice,
    then fade out over CONFINE_BLEND_DM, so the bottom does not widen abruptly under the hem.

    A skirt under a kurta or wide trouser legs (palazzos) flare far beyond the top's hem;
    fading back to their own drape there made them balloon out under the hem. carry_down first takes
    in all of that cloth below the hem by the amount it is gathered at the hem (per direction from the
    top's centre; cloth already inside the top's outline, like the inner sides of trouser legs, stays),
    so it keeps flaring at its own rate but starts from where the top lets it out."""

    def __init__(self, outer: np.ndarray, outer_normals: np.ndarray | None = None):
        self.outer, self.normals = outer, outer_normals
        self.tree = cKDTree(outer) if outer_normals is not None else None
        self.top, self.hem = outer[:, 1].max(), outer[:, 1].min()
        self.n = int(np.floor((self.top - self.hem) / SLICE_DM)) + 1
        band = np.minimum(np.floor((self.top - outer[:, 1]) / SLICE_DM).astype(int), self.n - 1)
        self.slices = []
        for b in range(self.n):
            pts = outer[band == b][:, [0, 2]]
            hull = convex_hull_2d(pts) if len(pts) >= 6 else None
            self.slices.append((hull, polygon_centroid(hull)) if hull is not None else None)

    def carry_down(self, G: np.ndarray, skirt: np.ndarray) -> np.ndarray:
        """Take in hanging cloth (bool mask) below the top's hem by what the hem gathers in, per direction."""
        hem_slice = next((s for s in reversed(self.slices) if s is not None), None)
        y = G[:, 1]
        at_hem = np.flatnonzero(skirt & (np.abs(y - self.hem) < SLICE_DM))
        below = np.flatnonzero(skirt & (y < self.hem))
        if hem_slice is None or len(at_hem) < 6 or len(below) == 0:
            return G
        top_hull, c = hem_slice
        cloth_hull = convex_hull_2d(G[at_hem][:, [0, 2]])
        if not _inside_convex(cloth_hull, c):
            return G
        G = G.copy()
        d = G[below][:, [0, 2]] - c
        r = np.linalg.norm(d, axis=1) + 1e-12
        u = d / r[:, None]
        room = hull_radius(top_hull, c, u) - CONFINE_DM
        gathered = np.maximum(hull_radius(cloth_hull, c, u) - room, 0)
        new_r = np.maximum(r - gathered, np.minimum(r, room))
        G[below, 0] = c[0] + u[:, 0] * new_r
        G[below, 2] = c[1] + u[:, 1] * new_r
        return G

    def __call__(self, G: np.ndarray, covered_only: bool = False) -> np.ndarray:
        """Pull cloth in; with covered_only, only cloth above the top's hem (hidden by the top)."""
        G = G.copy()
        y = G[:, 1]
        if covered_only:
            w = (y >= self.hem).astype(float)
        else:
            # full strength down to one slice below the hem (the top clears what lies within a slice of
            # each of its slices), then fading out
            start = self.hem - SLICE_DM
            w = np.clip((y - (start - CONFINE_BLEND_DM)) / CONFINE_BLEND_DM, 0, 1)
            w = w * w * (3 - 2 * w)
        band = np.clip(np.floor((self.top - y) / SLICE_DM).astype(int), 0, self.n - 1)
        active = (w > 0) & (y <= self.top)
        for b in np.unique(band[active]):
            ids = np.flatnonzero(active & (band == b))
            for nb in (b - 1, b, b + 1):          # the top's slices this cloth is near in height
                if not 0 <= nb < self.n or self.slices[nb] is None:
                    continue
                hull, c = self.slices[nb]
                d = G[ids][:, [0, 2]] - c
                r = np.linalg.norm(d, axis=1) + 1e-12
                room = hull_radius(hull, c, d / r[:, None]) - CONFINE_DM
                new_r = r - w[ids] * np.maximum(r - np.maximum(room, 0), 0)
                G[ids, 0] = c[0] + d[:, 0] / r * new_r
                G[ids, 2] = c[1] + d[:, 1] / r * new_r
        if self.tree is not None:
            # The top's surface can dip inside its convex outline (the small of the back, below a belly):
            # within reach of it, cloth less than CONFINE_DM behind it moves in along its normal.
            ids = np.flatnonzero(active)
            dist, k = self.tree.query(G[ids])
            near = dist < CONFINE_REACH_DM
            ids, k = ids[near], k[near]
            n = self.normals[k]
            behind = np.einsum("ij,ij->i", G[ids] - self.outer[k], n)     # > 0: in front of the top
            move = np.clip(behind + CONFINE_DM, 0, CONFINE_STEP_DM) * w[ids]
            G[ids] -= move[:, None] * n
        return G


def surface_samples(G: np.ndarray, normals: np.ndarray, triangles: np.ndarray,
                    keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals) spread over the triangles whose corners are all in `keep`: each corner, edge
    midpoint and centroid, so horizontal slices of a mesh with sparse rings are full rings."""
    tri = triangles[keep[triangles].all(axis=1)]
    weights = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5], [1 / 3, 1 / 3, 1 / 3]])
    pts = np.einsum("sk,tkd->tsd", weights, G[tri]).reshape(-1, 3)
    nrm = np.einsum("sk,tkd->tsd", weights, normals[tri]).reshape(-1, 3)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    return pts, nrm


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area centroid of a simple polygon (vertices in order)."""
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return poly.mean(axis=0)
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6 * area)


def _inside_convex(hull: np.ndarray, p: np.ndarray) -> bool:
    """Is p inside the convex polygon `hull` (CCW)?"""
    e = np.roll(hull, -1, axis=0) - hull
    q = p - hull
    return bool(np.all(e[:, 0] * q[:, 1] - e[:, 1] * q[:, 0] >= 0))


def hull_radius(hull: np.ndarray, c: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Distance from c (inside the convex polygon `hull`, CCW) to its boundary along each direction.
    For a convex polygon this is the smallest t > 0 at which the ray reaches an edge's line:
    t = n_e . (a_e - c) / (n_e . d) over the edges whose outward normal n_e faces d."""
    a = hull
    e = np.roll(hull, -1, axis=0) - a
    n = np.stack([e[:, 1], -e[:, 0]], axis=1)                       # outward normal of a CCW edge
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    num = ((a - c) * n).sum(axis=1)
    den = directions @ n.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(den > 1e-9, num / den, np.inf)
    return t.min(axis=1)


def triangle_normals(P: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals of a triangle mesh."""
    a, b, c = (P[triangles[:, i]] for i in range(3))
    face_n = np.cross(b - a, c - a)
    n = np.zeros_like(P)
    for i in range(3):
        np.add.at(n, triangles[:, i], face_n)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def poke_through(shell: Shell, G: np.ndarray, skin: np.ndarray, skin_n: np.ndarray, reach_dm: float = 0.5):
    """Covered skin that is not behind the cloth: (skin indices, cloth vertex to push, how far the
    skin is in front of it (dm), direction to push).

    Body part: every covered skin vertex has its own cloth vertex (the row of A that copies it);
    the skin pokes through if that cloth vertex is not in front of it along the skin normal.
    Comparing with the *nearest* cloth vertex instead fails in creases (armpit), where the
    nearest cloth can be the other layer. Skirt: the skin within the skirt's height range is
    tested against its nearest skirt vertex and that vertex's normal."""
    hit, cloth, depth, direction = [], [], [], []
    own = np.flatnonzero(shell.own >= 0)
    v = own[shell.covered[own]]
    d = ((skin[v] - G[shell.own[v]]) * skin_n[v]).sum(axis=1)
    hit.append(v), cloth.append(shell.own[v]), depth.append(d), direction.append(skin_n[v])

    sk = np.flatnonzero(shell.part == SKIRT)
    if len(sk):
        normals = triangle_normals(G, shell.triangles)
        top, hem = G[sk, 1].max(), G[sk, 1].min()
        s = np.flatnonzero((skin[:, 1] < top - 0.2) & (skin[:, 1] > hem + 0.2))
        dist, k = cKDTree(G[sk]).query(skin[s])
        s, g = s[dist < reach_dm], sk[k[dist < reach_dm]]
        hit.append(s), cloth.append(g), depth.append(((skin[s] - G[g]) * normals[g]).sum(axis=1))
        direction.append(normals[g])

    hit, cloth, depth, direction = (np.concatenate(x) for x in (hit, cloth, depth, direction))
    bad = depth > -CLEARANCE_DM / 2
    return hit[bad], cloth[bad], depth[bad], direction[bad]


def _push_out(G: np.ndarray, skin: np.ndarray, skin_n: np.ndarray, tree: cKDTree, clearance: float,
              reach: float = np.inf, step: float = np.inf) -> np.ndarray:
    """Move cloth vertices that are closer than `clearance` to the skin (or inside it) out along the
    nearest skin vertex's normal: signed distance d = (g - p) . n_p, moved by clearance - d.
    Vertices farther than `reach` from every surface point are left alone; a move is at most `step`
    (against another garment several small passes with smoothing in between avoid spikes)."""
    dist, idx = tree.query(G)
    n = skin_n[idx]
    d = ((G - skin[idx]) * n).sum(axis=1)
    deficit = np.where(dist < reach, np.clip(clearance - d, 0.0, step), 0.0)
    return G + deficit[:, None] * n


def _push_out_layer(G: np.ndarray, G_n: np.ndarray, under: np.ndarray, under_n: np.ndarray, tree: cKDTree,
                    clearance: float, reach: float, step: float) -> np.ndarray:
    """Like _push_out against a garment worn underneath, but the cloth moves along its own outward
    normal, and only where the two surfaces face the same way. In a crease of the inner garment (the
    seat of baggy trousers) the nearest inner point faces sideways; moving along that normal shoved the
    top sideways and, with smoothing, inwards."""
    dist, idx = tree.query(G)
    n = under_n[idx]
    d = ((G - under[idx]) * n).sum(axis=1)
    agree = (n * G_n).sum(axis=1)
    deficit = np.where((dist < reach) & (agree > 0.5), np.clip(clearance - d, 0.0, step), 0.0)
    return G + deficit[:, None] * G_n


def _umbrella_operator(triangles: np.ndarray, n: int, boundary: np.ndarray) -> csr_matrix:
    """Row-normalised adjacency: (W @ P)_i is the mean of i's neighbours (boundary: boundary neighbours)."""
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    open_edge = counts == 1                               # open edges appear in one triangle only
    i, j = edges[:, 0], edges[:, 1]
    # Interior vertices average all their neighbours; boundary vertices only their neighbours
    # along the boundary curve.
    rows = np.concatenate([i, j])
    cols = np.concatenate([j, i])
    use = np.concatenate([~boundary[i] | open_edge, ~boundary[j] | open_edge])
    W = coo_matrix((np.ones(use.sum()), (rows[use], cols[use])), shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    lonely = deg == 0                                     # isolated: keep in place
    W = diags(1.0 / np.where(lonely, 1.0, deg)) @ W
    return (W + diags(lonely.astype(float))).tocsr()


# ---------------------------------------------------------------- building a shell
def clip_mesh(triangles: np.ndarray, f: np.ndarray):
    """Keep the part of a triangle mesh where f < 0, cutting triangles along the iso-line f = 0.

    Returns (vertex definitions, triangles, on-cut flags). A vertex definition (a, b, t)
    means (1 - t) * v_a + t * v_b; original vertices are (a, a, 0). Edge points are shared
    between neighbouring triangles, so the result stays a connected mesh.
    """
    inside = f < 0
    defs: dict[tuple[int, int], int] = {}
    vdefs: list[tuple[int, int, float]] = []
    on_cut: list[bool] = []

    def vertex(a: int) -> int:
        key = (a, a)
        if key not in defs:
            defs[key] = len(vdefs)
            vdefs.append((a, a, 0.0))
            on_cut.append(False)
        return defs[key]

    def edge_point(a: int, b: int) -> int:                # a inside, b outside
        key = (min(a, b), max(a, b))
        if key not in defs:
            lo, hi = key
            t = f[lo] / (f[lo] - f[hi])
            defs[key] = len(vdefs)
            vdefs.append((lo, hi, float(np.clip(t, 0.0, 1.0))))
            on_cut.append(True)
        return defs[key]

    n_in = inside[triangles].sum(axis=1)
    out = [[vertex(a), vertex(b), vertex(c)] for a, b, c in triangles[n_in == 3]]
    for tri in triangles[(n_in == 1) | (n_in == 2)]:
        ins = inside[tri]
        odd = int(np.flatnonzero(ins != (ins.sum() == 2))[0])   # the vertex on its own side
        a, b, c = np.roll(tri, -odd)                      # a is the odd one out, winding kept
        if inside[a]:                                     # one vertex inside: a small triangle
            out.append([vertex(a), edge_point(a, b), edge_point(a, c)])
        else:                                             # two inside: a quad split in two
            ab, ac = edge_point(b, a), edge_point(c, a)
            out.append([ab, vertex(b), vertex(c)])
            out.append([ab, vertex(c), ac])
    return np.array(vdefs), np.array(out, dtype=np.int64).reshape(-1, 3), np.array(on_cut)


def _quads_to_triangles(quads: np.ndarray) -> np.ndarray:
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def _top_field(model: BodyModel, V: np.ndarray, cut: Cut, hem_y: float) -> np.ndarray:
    """Cut field for the body part: positive below the hem, on the head/neck, beyond the sleeves,
    above the neckline."""
    f = hem_y - V[:, 1]
    f = np.maximum(f, model.bone_weight(HEAD_BONES) - 0.5)
    # (no cut along the legs: the hem is at most 0.92 of the way to the crotch, so the legs are below it;
    # cutting where the thigh bones take over made a long top's hem rise to the hips at the sides, a
    # bodysuit's leg opening)
    for side in "LR":
        S = model.joint(V, f"upperarm01.{side}____head")      # shoulder joint
        W = model.joint(V, f"wrist.{side}____head")
        axis = W - S
        length = np.linalg.norm(axis)
        along = (V - S) @ (axis / length)                     # distance down the arm from the shoulder
        arm = model.bone_weight(ARM_BONES) * (np.sign(V[:, 0]) == np.sign(S[0]))
        if cut.sleeve <= 0:
            f_arm = arm - 0.5                                 # armhole where the arm's weight passes 1/2
        else:
            f_arm = np.minimum(arm - 0.5, along - cut.sleeve * length)
        f = np.maximum(f, f_arm)

    if cut.neckline == "strapless":           # straight across above the bust, front and back, no shoulders
        return np.maximum(f, V[:, 1] - (V[model.landmarks["bust"], 1] + STRAPLESS_ABOVE_BUST_DM))
    depth_front, half_width, depth_back, shape = NECKLINES[cut.neckline]
    neck = model.joint(V, "neck01____head")
    x = np.abs(V[:, 0] - neck[0]) / half_width
    profile = np.clip(1 - x, 0, None) if shape == "v" else np.clip(1 - x**2, 0, None)
    depth = np.where(V[:, 2] > neck[2], depth_front, depth_back) * profile
    f_neck = np.minimum(V[:, 1] - (neck[1] - depth), half_width - np.abs(V[:, 0] - neck[0]))
    return np.maximum(f, f_neck)


def _bottom_field(model: BodyModel, V: np.ndarray, top_y: float, leg: float) -> np.ndarray:
    """Cut field for trousers, shorts and briefs: positive above the waistband, on the hands (they
    hang beside the hips), on the feet, and down each leg beyond `leg` of the hip -> ankle distance."""
    f = V[:, 1] - top_y
    f = np.maximum(f, model.bone_weight(ARM_BONES) - 0.5)
    f = np.maximum(f, model.bone_weight(("foot", "toe")) - 0.5)
    leg_weight = model.bone_weight(LEG_BONES)
    for side in "LR":
        H = model.joint(V, f"upperleg01.{side}____head")      # hip joint
        K = model.joint(V, f"foot.{side}____head")            # ankle
        axis = K - H
        length = np.linalg.norm(axis)
        along = (V - H) @ (axis / length)                     # distance down the leg from the hip joint
        this_leg = leg_weight * (np.sign(V[:, 0]) == np.sign(H[0]))
        f = np.maximum(f, np.minimum(this_leg - 0.5, along - leg * length))
    return f


def body_heights(model: BodyModel) -> tuple[float, float, float]:
    """(skirt top = waist, crotch, ankle) heights on the canonical body, decimetres: what cut fractions use."""
    V = model.vertices(ShapeParams(0.5))
    skirt_top = V[np.unique(model.groups["helper-skirt"].faces), 1].max()
    return skirt_top, V[model.landmarks["crotch"], 1], model.joint(V, "foot.L____head")[1]


@dataclass
class _CentreLine:
    """The middle of the body by height (x, z), and the vertical line a flared skirt hangs centred under.

    A gown's skirt follows the body only where it is close to it. Widened about the body's own line
    all the way down (the waist ~4 cm in front of the seat), its back ballooned into a bustle while
    the front fell straight; it now moves over to the line through `axis` (x, z) from `top` (the waist)
    down, smoothly over CENTRE_DROP_DM, by `weight`. Both use the body, not the cloth: a 1.5 cm slice
    of a skirt often holds only part of a tilted ring, whose own middle is far off (a front half-ring
    was pushed back, the next one forward, and smoothing turned the sawtooth into a bump and a dip)."""

    heights: np.ndarray                      # ascending, decimetres
    mids: np.ndarray                         # (n, 2) the body's middle (x, z) at each height
    axis: np.ndarray                         # (2,) x, z of the line
    top: float
    weight: float

    def mid(self, y: float) -> np.ndarray:
        return np.array([np.interp(y, self.heights, self.mids[:, 0]), np.interp(y, self.heights, self.mids[:, 1])])

    def shift(self, y: float, flare: float | None = None) -> np.ndarray:
        """How far the slice at height y moves towards the line: smoothly more going down, and as far as the
        skirt is flared there (`flare`, its silhouette scale; full at 1 + ROUND_FULL), else by `weight`."""
        u = float(np.clip((self.top - y) / CENTRE_DROP_DM, 0.0, 1.0))
        w = self.weight if flare is None else float(np.clip((flare - 1.0) / ROUND_FULL, 0.0, 1.0)) * (self.weight > 0)
        return w * u * u * (3 - 2 * u) * (self.axis - self.mid(y))


def _widen_round(xz: np.ndarray, k: np.ndarray, centre: _CentreLine | None = None, y: float = 0.0) -> np.ndarray:
    """Widen one horizontal slice of cloth by the factors `k` the round way a skirt does: every vertex
    moves out from the middle by the same amount, the mean radius times (k - 1), front and back by
    SKIRT_DEPTH of that; then the slice moves towards the line it hangs under (_CentreLine).
    Multiplying each radius instead magnified the shape of the body under it: at the hips the seat,
    farther from the middle than the belly, became a bustle. Widened as much front and back as at the
    sides, a gown looked inflated around the hips and seat from the side (the photo shows only its
    width). (Narrowing is the same all round, never closer than 0.3 of the radius.)"""
    c = xz.mean(axis=0) if centre is None else centre.mid(y)
    d = xz - c
    r = np.linalg.norm(d, axis=1) + 1e-12
    grow = (k - 1.0) * r.mean()
    step = d / r[:, None] * grow[:, None]
    step[:, 1] *= np.where(grow > 0, SKIRT_DEPTH, 1.0)
    out = np.where((grow < 0)[:, None], c + d / r[:, None] * np.maximum(r + grow, 0.3 * r)[:, None], xz + step)
    return out if centre is None else out + centre.shift(y, float(np.mean(k)))


def _outline_radius(points: np.ndarray, c: np.ndarray, d: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """For each ray from `c` (directions `d`), the radius of the outline of `points` (x, z) that keeps its
    dips, unlike the convex hull: the farthest point in each OUTLINE_BIN of angle, interpolated around
    between bins (a garment's vertices are ~15 degrees apart at the front of the crotch). Where the
    points leave a gap wider than OUTLINE_GAP (part of a ring), the hull's radius `fallback` is kept."""
    p = points - c
    rp = np.linalg.norm(p, axis=1)
    bins = np.round(np.arctan2(p[:, 1], p[:, 0]) / OUTLINE_BIN).astype(int)
    ub, inv = np.unique(bins, return_inverse=True)
    rmax = np.full(len(ub), -np.inf)
    np.maximum.at(rmax, inv, rp)
    a = ub * OUTLINE_BIN
    if np.diff(np.concatenate([a, [a[0] + 2 * np.pi]])).max() > OUTLINE_GAP:
        return fallback
    theta = np.arctan2(d[:, 1], d[:, 0])
    return np.minimum(fallback, np.interp(theta, a, rmax, period=2 * np.pi))


def _seam_y(cut: Cut, skirt_top: float, crotch_y: float) -> float:
    """Height where a skirt piece starts: the waist, or lower for a drop-waist peplum (Cut.seam)."""
    return skirt_top - (min(max(cut.seam, 0.0), 0.75) * (skirt_top - crotch_y) if cut.kind == "peplum" else 0.0)


def _band_field(model: BodyModel, V: np.ndarray) -> np.ndarray:
    """A bandeau: the torso between 8 cm below and 5 cm above the bust apex, without the arms."""
    bust_y = V[model.landmarks["bust"], 1]
    f = np.maximum(V[:, 1] - (bust_y + 0.5), (bust_y - 0.8) - V[:, 1])
    f = np.maximum(f, model.bone_weight(ARM_BONES) - 0.5)
    return np.maximum(f, model.bone_weight(HEAD_BONES) - 0.5)


def build_shell(model: BodyModel, cut: Cut) -> Shell:
    """Cut the shell for `cut` out of the canonical (average, sex 0.5) body."""
    if cut.kind not in KINDS + UNDERWEAR:
        raise ValueError(f"unknown garment kind {cut.kind!r}; expected one of {KINDS}")
    V = model.vertices(ShapeParams(0.5))
    lm = model.landmarks
    skirt_quads = model.groups["helper-skirt"].faces
    skirt_ids = np.unique(skirt_quads)
    skirt_top = V[skirt_ids, 1].max()

    pieces = []        # (vertex defs, triangles, on_cut, part)
    covered = np.zeros(model.n_body, bool)
    crotch_y, navel_y = V[lm["crotch"], 1], V[lm["navel"], 1]
    f = None
    if cut.kind in ("tshirt", "tanktop", "shirt", "peplum", "dress", "kurta"):
        if cut.kind in ("dress", "kurta", "peplum"):
            hem_y = _seam_y(cut, skirt_top, crotch_y) - 0.3    # bodice tucks 3 cm under the skirt
        else:
            waist_y = V[lm["waist"], 1]
            hem_y = waist_y + min(cut.top_hem, 0.92) * (crotch_y - waist_y)
        f = _top_field(model, V, cut, hem_y)
    elif cut.kind == "bra":
        f = _band_field(model, V)
    elif cut.kind in ("shorts", "pants", "straight_pants", "palazzo"):
        f = _bottom_field(model, V, navel_y, cut.leg)        # a mid-rise waistband at the navel
    elif cut.kind == "briefs":
        f = _bottom_field(model, V, crotch_y + 0.6 * (navel_y - crotch_y), cut.leg)
    if f is not None:
        covered = f[: model.n_body] < -0.1
        pieces.append((*clip_mesh(_quads_to_triangles(model.groups["body"].faces), f), BODY))
    if cut.kind in WITH_SKIRT:
        ankle_y = model.joint(V, "foot.L____head")[1]
        seam_y = _seam_y(cut, skirt_top, crotch_y)            # a peplum's flounce is measured from its seam
        hem_y = (seam_y if cut.kind == "peplum" else skirt_top) - cut.skirt_length * (skirt_top - ankle_y)
        f = np.full(len(V), np.inf)
        f[skirt_ids] = np.maximum(hem_y - V[skirt_ids, 1], V[skirt_ids, 1] - seam_y)
        pieces.append((*clip_mesh(_quads_to_triangles(skirt_quads), f), SKIRT))

    rows, cols, vals, tris, parts, cut_flags = [], [], [], [], [], []
    offset = 0
    for vdefs, triangles, on_cut, part in pieces:
        a, b, t = vdefs[:, 0].astype(np.int64), vdefs[:, 1].astype(np.int64), vdefs[:, 2]
        r = np.arange(len(vdefs)) + offset
        rows += [r, r]
        cols += [a, b]
        vals += [1 - t, t]
        tris.append(triangles + offset)
        parts.append(np.full(len(vdefs), part))
        cut_flags.append(on_cut)
        offset += len(vdefs)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(offset, len(V))).tocsr()
    triangles = np.concatenate(tris)
    part = np.concatenate(parts)

    # Open edges (a hem, a sleeve end, the skirt's top) appear in exactly one triangle.
    e = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    boundary = np.zeros(offset, bool)
    boundary[edges[counts == 1].ravel()] = True

    P = A @ V
    skirt_s = np.zeros(offset)
    sk = part == SKIRT
    if sk.any():
        top, bottom = P[sk, 1].max(), P[sk, 1].min()
        skirt_s[sk] = (top - P[sk, 1]) / max(top - bottom, 1e-9)
    own = np.full(model.n_body, -1)
    body_rows = np.flatnonzero(part == BODY)
    copies = body_rows[np.isclose(A[body_rows].max(axis=1).toarray().ravel(), 1.0)]
    own[A[copies].argmax(axis=1).A1] = copies
    sleeve_t, sleeve_w = _sleeve_coordinates(model, V, cut, A, P, part)
    return Shell(cut, A, triangles, part, boundary, skirt_s, covered & (own >= 0), own,
                 _drape_groups(model, cut, A, P, part, crotch_y), sleeve_t=sleeve_t, sleeve_w=sleeve_w)


def _sleeve_coordinates(model: BodyModel, V: np.ndarray, cut: Cut, A: csr_matrix, P: np.ndarray,
                        part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(t, w) per shell vertex: t = distance down the arm from the shoulder joint over the sleeve's length
    (0..1), w = smoothstep of the arm's skinning weight from 0.35 to 0.8 (0 on the torso), on sleeves only."""
    t, w = np.zeros(len(P)), np.zeros(len(P))
    if cut.sleeve <= 0 or cut.kind not in TOPS:
        return t, w
    arm = A @ model.bone_weight(ARM_BONES)
    body = part == BODY
    for side in "LR":
        S = model.joint(V, f"upperarm01.{side}____head")
        Wr = model.joint(V, f"wrist.{side}____head")
        axis = Wr - S
        length = np.linalg.norm(axis)
        mine = body & (np.sign(P[:, 0]) == np.sign(S[0]))
        along = (P[mine] - S) @ (axis / length)
        t[mine] = np.clip(along / (cut.sleeve * length), 0, 1)
        a = np.clip((arm[mine] - 0.35) / 0.45, 0, 1)
        w[mine] = a * a * (3 - 2 * a)
    return t, w


def _drape_groups(model: BodyModel, cut: Cut, A: csr_matrix, P: np.ndarray, part: np.ndarray,
                  crotch_y: float) -> list[tuple[np.ndarray, str]]:
    """Which cloth is draped together, slice by slice. Sleeves follow the arms and are not draped;
    below the crotch each leg is its own group (one convex hull around both legs would web them)."""
    body = part == BODY
    groups = []
    if cut.kind in TOPS:
        groups.append((np.flatnonzero(body & (A @ model.bone_weight(ARM_BONES) < 0.5)), "torso"))
    elif cut.kind in BOTTOMS:
        on_leg = body & (A @ model.bone_weight(LEG_BONES) >= 0.5) & (P[:, 1] < crotch_y)
        groups.append((np.flatnonzero(body & ~on_leg), "hips"))
        groups += [(np.flatnonzero(on_leg & (np.sign(P[:, 0]) == s)), "leg") for s in (-1, 1)]
    if (part == SKIRT).any():
        if cut.kind == "kurta":   # a tunic: body and skirt hang as one, straight down from the chest
            torso = groups.pop(0)[0] if groups else np.zeros(0, int)
            groups.insert(0, (np.concatenate([torso, np.flatnonzero(part == SKIRT)]), "torso"))
        else:
            groups.append((np.flatnonzero(part == SKIRT), "skirt"))
    return [(g, mode) for g, mode in groups if len(g)]
