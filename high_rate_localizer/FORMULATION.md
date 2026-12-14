# High-rate localizer formulation

This document states the implemented localization pipeline using standard
robotics frame and transformation notation. It describes the estimator in the
code; it is not a different or idealized algorithm.

## 1. Frames and notation

The coordinate frames are

- $W$: world frame, FLU convention;
- $B$: drone/body frame, FLU convention;
- $C$: OpenCV camera optical frame ($x$ right, $y$ down, $z$ forward).

The notation $^{A}\mathbf R_B\in\mathrm{SO}(3)$ rotates a vector expressed in
frame $B$ into frame $A$. The vector $^{A}\mathbf p_P\in\mathbb R^3$ is the
position of point or frame origin $P$, expressed in frame $A$. Thus

$$
{}^{A}\mathbf T_B =
\begin{bmatrix}
{}^{A}\mathbf R_B & {}^{A}\mathbf p_B\\
\mathbf 0^\mathsf T & 1
\end{bmatrix}
\in\mathrm{SE}(3),
\qquad
{}^{A}\mathbf p_P
= {}^{A}\mathbf R_B\,{}^{B}\mathbf p_P + {}^{A}\mathbf p_B.
$$

The calibrated camera mount supplies the fixed extrinsics

$$
{}^{B}\mathbf R_C
\quad\text{and}\quad
{}^{B}\mathbf p_C.
$$

The controller quaternion $\mathbf q_{WB}=(q_x,q_y,q_z,q_w)$ represents
$^{W}\mathbf R_B$. A hat, as in $^{W}\hat{\mathbf p}_{C,k}$, denotes an
estimated quantity at image time $t_k$.

The implementation names $^{C}\mathbf R_W$ `world_to_camera_rotation` and its
translation $^{C}\mathbf t_W$ `tvec_world_to_camera`. They form the OpenCV
world-to-camera mapping

$$
{}^{C}\mathbf p_{P_i}
= {}^{C}\mathbf R_W\,{}^{W}\mathbf p_{P_i}
  + {}^{C}\mathbf t_W.
\tag{1}
$$

All mapped markers lie on the horizontal plane $z=z_0$.

## 2. Image measurements

Only the luma plane is used. When `processing_crop` is enabled, detection runs
on that rectangle and every centroid is shifted back by the crop origin, so all
later equations use full-frame pixel coordinates and the full-frame calibration.

For grayscale image $I_k(\mathbf u)$ and intensity threshold $\tau_I$, the
binary image is

$$
M_k(\mathbf u)=\mathbb 1[I_k(\mathbf u)>\tau_I].
$$

For each 8-connected component $\mathcal C_j$, the measured image point is its
centroid

$$
\mathbf z_{j,k}
=\frac{1}{|\mathcal C_j|}\sum_{\mathbf u\in\mathcal C_j}\mathbf u
=\begin{bmatrix}u_{j,k}&v_{j,k}\end{bmatrix}^{\mathsf T}.
\tag{2}
$$

A component is retained only when its area, bounding-box aspect ratio, and fill
ratio satisfy

$$
A_{\min}\leq |\mathcal C_j|\leq A_{\max},\qquad
0.5\leq \frac{w_j}{h_j}\leq2,
\qquad
\frac{|\mathcal C_j|}{w_jh_j}\geq\tau_f.
\tag{3}
$$

At most $N_{\mathrm{blob}}$ components are retained, the largest by area
(`detector.maximum_candidates`, configurable from 4 to 64; default 64). They
are kept sorted by decreasing area.

## 3. Calibrated projection model

Let

$$
\mathbf K=
\begin{bmatrix}
f_x&s&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
$$

For $^{C}\mathbf p=[X,Y,Z]^\mathsf T$, define $x=X/Z$, $y=Y/Z$, and
$r^2=x^2+y^2$. The configured five-parameter OpenCV distortion model is

$$
\begin{aligned}
x_d &=x(1+k_1r^2+k_2r^4+k_3r^6)+2p_1xy+p_2(r^2+2x^2),\\
y_d &=y(1+k_1r^2+k_2r^4+k_3r^6)+p_1(r^2+2y^2)+2p_2xy,\\
\pi_d({}^{C}\mathbf p)&=
\begin{bmatrix}
f_xx_d+sy_d+c_x\\ f_yy_d+c_y
\end{bmatrix}.
\end{aligned}
\tag{4}
$$

Consequently, the predicted pixel for world point $P_i$ is

$$
\hat{\mathbf z}_i
=\pi_d\!\left({}^{C}\mathbf R_W\,{}^{W}\mathbf p_{P_i}
+{}^{C}\mathbf t_W\right).
\tag{5}
$$

`undistortPoints` applies the inverse of (4) numerically and returns normalized
coordinates $(\xi_i,\eta_i)$, corresponding to the camera ray
$[\xi_i,\eta_i,1]^\mathsf T$.

## 4. MyGrid identity bootstrap

Four slots are initialized from the four largest blobs. Their points are
ordered by angle about their centroid (clockwise in image coordinates) and then
rotated so that slot 0 is the point with the smallest $u+v$, the image-space
top-left point. The quadrilateral is accepted only if it is square-like: every
side is at least 4 px, the longest side is at most $1.8\times$ the shortest,
and the two diagonals differ by less than a factor of $1.35$. Each later frame
moves a slot to the nearest unassigned blob within the projection gate
$\gamma$; the slots are updated only when at least three of them find a blob.

The decoder samples one pixel per slot. With $\bar{\mathbf z}_j$ the rounded
slot position, the slot state at frame time $t$ is

$$
b_j(t)=\mathbb 1\!\left[I(\bar{\mathbf z}_j,t)\ge\tau_I\right],
$$

taken from the stored frame nearest to $t$, provided that frame lies within
$0.45T_b$ of $t$. Here $T_b$ is the configured bit duration. A packet has
$L+D$ bits: an $L$-bit payload followed by the $D$-bit delimiter pattern. For
a packet starting at $t_0$, the marker ID in slot $j$ is

$$
d_j=\sum_{\ell=0}^{L-1} b_{j,\ell}\,2^{L-1-\ell},
\qquad
b_{j,\ell}=b_j\!\left(t_0+(\ell+\tfrac12)T_b\right).
\tag{6}
$$

Each bit is valid only if the samples at the bit center and at $\pm0.2T_b$
agree. The packet phase $t_0$ is searched over the frame times in the first
packet duration of the history. The history keeps $3.5(L+D)T_b$ seconds and
must span at least $1.8$ packets. For a candidate $t_0$, every complete packet
in the history must decode to the same ID in every slot, with at least two
complete packets per slot. The delimiter mismatch rate, pooled over all slots
and packets, must not exceed $0.08$. Among valid phases, the decoder keeps the
one with the lowest cost
$1000\cdot(\text{mismatch rate})+\sum(\text{sample time errors})/T_b$.

Let the observed cyclic signature be
$\mathbf d=(d_0,d_1,d_2,d_3)$. It identifies the unique tile $g$ and cyclic
rotation $r\in\{0,1,2,3\}$ satisfying

$$
d_j=s^g_{(j+r)\bmod4},\qquad j\in\{0,1,2,3\}.
\tag{7}
$$

If more than one (tile, rotation) pair satisfies (7), the signature is
rejected. The map loader already rejects rotationally symmetric signatures and
signatures that repeat under cyclic rotation, so a valid map yields at most one
match. The match produces four absolute correspondences
$(\mathbf z_i,{}^{W}\mathbf p_{P_i})$ for the initial planar pose solve (§6).

## 5. Absolute correspondence association during tracking

### Known MyGrid tile

The shared attitude determines the expected world-to-camera rotation

$$
{}^{C}\bar{\mathbf R}_W
=(^{B}\mathbf R_C)^\mathsf T(^{W}\mathbf R_B)^\mathsf T.
\tag{8}
$$

Given a predicted camera center $^{W}\check{\mathbf p}_C$, the corresponding
translation is

$$
{}^{C}\check{\mathbf t}_W
=-{}^{C}\bar{\mathbf R}_W\,{}^{W}\check{\mathbf p}_C.
\tag{9}
$$

Each known tile marker is projected with (5) using (8)--(9), then greedily
paired to the nearest as-yet-unassigned blob inside pixel gate $\gamma$:

$$
j^*(i)=\arg\min_{j\notin\mathcal A}
\left\|\mathbf z_j-\hat{\mathbf z}_i\right\|_2,
\qquad
\left\|\mathbf z_{j^*(i)}-\hat{\mathbf z}_i\right\|_2<\gamma.
\tag{10}
$$

Markers are visited in map order, so the pairing is greedy, not a global
assignment. The landing-tile path uses $4\gamma$ and needs all four markers.
The landing tile is the one the controller requests, or the configured default
tile if the requested one is not in the map. The takeoff-tile path uses
$4\gamma$ until the first shared-attitude pose of the session has been accepted
and $\gamma$ afterward; it needs at least two markers. Recovery from `lost` on
the start tile (§8) centres the gate on the last accepted camera position
without the velocity prediction (23) and needs all four markers.

### Unlabelled HyperGrid

Let $\mathbf o=[o_x,o_y,z_0]^\mathsf T$ be the grid origin and $s_g$ the
HyperGrid spacing. Lattice point $(m,n)\in\mathbb Z^2$ is

$$
{}^{W}\mathbf p_{m,n}
=\mathbf o+s_g
\begin{bmatrix}m+\tfrac12&n+\tfrac12&0\end{bmatrix}^{\mathsf T}.
\tag{11}
$$

For undistorted blob $j$, transform its camera ray into the world frame and
intersect it with the marker plane:

$$
\begin{aligned}
{}^{C}\mathbf r_j&=
\begin{bmatrix}\xi_j&\eta_j&1\end{bmatrix}^{\mathsf T},\\
{}^{W}\mathbf r_j&=(^{C}\bar{\mathbf R}_W)^\mathsf T{}^{C}\mathbf r_j,\\
\lambda_j&=\frac{z_0-{}^{W}\check p_{C,z}}{{}^{W}r_{j,z}},\\
{}^{W}\tilde{\mathbf p}_j
&={}^{W}\check{\mathbf p}_C+\lambda_j{}^{W}\mathbf r_j,
\qquad \lambda_j>0.
\end{aligned}
\tag{12}
$$

The absolute lattice indices are obtained by nearest-cell quantization:

$$
\hat m_j=\operatorname{round}\!\left(
\frac{{}^{W}\tilde p_{j,x}-o_x}{s_g}-\frac12\right),
\qquad
\hat n_j=\operatorname{round}\!\left(
\frac{{}^{W}\tilde p_{j,y}-o_y}{s_g}-\frac12\right).
\tag{13}
$$

The association is accepted if

$$
\left\|{}^{W}\tilde{\mathbf p}_{j,xy}
-{}^{W}\mathbf p_{\hat m_j,\hat n_j,xy}\right\|_2
\leq \tau_gs_g.
\tag{14}
$$

The matcher returns nothing when the predicted camera is not above the marker
plane (${}^{W}\check p_{C,z}\le z_0$). Rays with $|{}^{W}r_{j,z}|<10^{-8}$ or
$\lambda_j\le0$ are skipped. Only the lowest-error blob is retained for a
duplicated lattice cell. A blob whose plane intersection lies within
$\max(12\,\mathrm{mm},\,0.7\,s_m)$ of any known MyGrid marker ($s_m$ = MyGrid
marker spacing) is excluded, so an always-on MyGrid cannot enter the HyperGrid
point set. Because (13) uses an anchored predicted camera position, the
unlabelled lattice is never used for a cold-start global position. HyperGrid
tracking needs at least four associated points.

### Correspondence selection

Every pose solve (bootstrap, MyGrid and HyperGrid) passes its associated points
through this selection, once per technique. Let $N_{\max}$ be
`shared_attitude_max_points` for (19) and `pnp_max_points` for (16) (each
`"all"` or 4 up to $N_{\mathrm{blob}}$; defaults 4 and `"all"`; AP3P caps PnP at 4),
$\mathbf c=[(W_{\mathrm{px}}-1)/2,(H_{\mathrm{px}}-1)/2]^\mathsf T$ the image
centre, and $\mathcal S_{k-1}$ the marker set the same technique used in the last accepted frame.
If more than $N_{\max}$ points are available, the $N_{\max}$ points with the
smallest

$$
\rho_i=\|\mathbf z_i-\mathbf c\|_2-h\,\mathbb 1[i\in\mathcal S_{k-1}]
\tag{14a}
$$

are kept, where $h$ is `pose_point_hysteresis_px`. Ties keep the input order.
This is a spatial hysteresis, not a time hold: a previously used marker is
replaced as soon as another marker is more than $h$ pixels closer to the
centre. If a technique's solve on its set is rejected and $h>0$, that set is
re-selected with $h=0$ and solved once more; the retry is kept only if that
technique's pose is accepted. Both $\mathcal S_{k-1}$ are cleared on entry to
`lost`.

## 6. Pose estimators

For $N$ associated world/image points, define the reprojection RMS

$$
e_{\mathrm{rms}}(\mathbf R,\mathbf t)
=\sqrt{\frac1N\sum_{i=1}^{N}
\left\|\mathbf z_i-
\pi_d(\mathbf R\,{}^{W}\mathbf p_{P_i}+\mathbf t)
\right\|_2^2}.
\tag{15}
$$

### Unconstrained planar PnP

The PnP estimate is

$$
(^{C}\hat{\mathbf R}_W,{}^{C}\hat{\mathbf t}_W)
=\arg\min_{\mathbf R\in\mathrm{SO}(3),\,\mathbf t\in\mathbb R^3}
\sum_{i=1}^{N}
\left\|\mathbf z_i-
\pi_d(\mathbf R\,{}^{W}\mathbf p_{P_i}+\mathbf t)
\right\|_2^2.
\tag{16}
$$

The initializer is `tracking.pnp_solver`: SQPnP (code default; at least 3
points), IPPE (selected by `config/localizer.json`; at least 4), iterative (at least 4), EPnP (at least 4) or AP3P (exactly
4). `solvePnPGeneric` returns one or more hypotheses (IPPE returns two). Each
hypothesis is refined by Levenberg--Marquardt (`solvePnPRefineLM`). A refined
hypothesis is discarded if the camera is not above the marker plane
(${}^{W}\hat p_{C,z}\le z_0$) or any point has camera depth
${}^{C}p_{P_i,z}\le10^{-6}$. Among the remaining hypotheses the solver keeps
the one with the lowest cost $J$. During tracking $J=e_{\mathrm{rms}}$. At
bootstrap a height prior is added:

$$
J=e_{\mathrm{rms}}
+10\frac{\left|({}^{W}\hat p_{C,z}-z_0)-d_0\right|}{d_0},
\tag{17}
$$

where $d_0$ is `initial_distance_m`. There is no fallback solver: if every
hypothesis is discarded, or fewer points than the solver minimum are available,
the PnP estimate is invalid for that frame.

### Translation with shared attitude

During normal tracking, rotation is fixed to (8), and only translation is
estimated. Let

$$
\mathbf a_i={}^{C}\bar{\mathbf R}_W\,{}^{W}\mathbf p_{P_i}
=\begin{bmatrix}a_{i,x}&a_{i,y}&a_{i,z}\end{bmatrix}^{\mathsf T}
$$

and let $(\xi_i,\eta_i)$ be the normalized undistorted measurement. Perspective
projection gives the two linear constraints

$$
\underbrace{\begin{bmatrix}
1&0&-\xi_i\\
0&1&-\eta_i
\end{bmatrix}}_{\mathbf A_i}
{}^{C}\mathbf t_W
=
\underbrace{\begin{bmatrix}
\xi_i a_{i,z}-a_{i,x}\\
\eta_i a_{i,z}-a_{i,y}
\end{bmatrix}}_{\mathbf b_i}.
\tag{18}
$$

Stacking all correspondences yields the SVD least-squares estimate

$$
{}^{C}\hat{\mathbf t}_W
=\arg\min_{\mathbf t}\|\mathbf A\mathbf t-\mathbf b\|_2^2
=\mathbf A^\dagger\mathbf b.
\tag{19}
$$

(19) minimizes an algebraic error in normalized image coordinates, not the
pixel reprojection error (15); $e_{\mathrm{rms}}$ is evaluated afterwards with
the full distortion model and is what the gate (25) tests. The estimator
requires at least two correspondences. Four are required for HyperGrid and
landing-tile tracking and for start-tile recovery; the two-point form is used
only while tracking the known takeoff tile.

During tracking, (16) and (19) are both run on every frame, each on its own
selected subset of the associated points (§5). PnP returns no solution when the set is smaller than
the solver minimum. Only the shared-attitude result decides whether a tracking
frame is accepted, drives the state machine and updates the prediction (23)--(24).
The PnP result is logged and used for the yaw-correction measurement (§8b). The
pose written to shared memory is selected separately (§8c).

## 7. Camera and drone pose recovery

From either estimator's world-to-camera transform,

$$
{}^{W}\hat{\mathbf R}_C=(^{C}\hat{\mathbf R}_W)^\mathsf T,
\qquad
{}^{W}\hat{\mathbf p}_C
=-(^{C}\hat{\mathbf R}_W)^\mathsf T{}^{C}\hat{\mathbf t}_W.
\tag{20}
$$

For unconstrained PnP, the inferred body attitude is

$$
{}^{W}\hat{\mathbf R}_B
={}^{W}\hat{\mathbf R}_C(^{B}\mathbf R_C)^\mathsf T.
\tag{21}
$$

For shared-attitude tracking, $^{W}\hat{\mathbf R}_B={}^{W}\mathbf R_B$ is
the supplied EKF attitude. Finally, the camera lever arm is removed to recover
the body origin:

$$
{}^{W}\hat{\mathbf p}_B
={}^{W}\hat{\mathbf p}_C
-{}^{W}\hat{\mathbf R}_B\,{}^{B}\mathbf p_C.
\tag{22}
$$

The published pose is
$({}^{W}\hat{\mathbf p}_B,{}^{W}\hat{\mathbf q}_B)$ in world FLU, with the
quaternion ordered $(x,y,z,w)$. Roll--pitch--yaw diagnostics use the
$R_z(\psi)R_y(\theta)R_x(\phi)$ convention.

## 8. Prediction and gating

The association prior is a bounded constant-velocity prediction. Here
$t_{k-1}$ is the capture time of the last accepted pose, not of the previous
frame, and ${}^{W}\hat{\mathbf p}_{C}$ is the camera position of the tracking
(shared-attitude) estimate:

$$
\Delta t_k=\operatorname{clip}(t_k-t_{k-1},0,0.30),
\qquad
{}^{W}\check{\mathbf p}_{C,k}
={}^{W}\hat{\mathbf p}_{C,k-1}+\Delta t_k{}^{W}\hat{\mathbf v}_{C,k-1}.
\tag{23}
$$

After a successful pose, for $10^{-5}<t_k-t_{k-1}<0.5$ s,

$$
\begin{aligned}
\tilde{\mathbf v}_k
&=\frac{{}^{W}\hat{\mathbf p}_{C,k}-{}^{W}\hat{\mathbf p}_{C,k-1}}
{t_k-t_{k-1}},\\
\bar{\mathbf v}_k
&=\begin{cases}
\tilde{\mathbf v}_k,&\|\tilde{\mathbf v}_k\|_2\leq1.5,\\
1.5\,\tilde{\mathbf v}_k/\|\tilde{\mathbf v}_k\|_2,&\text{otherwise},
\end{cases}\\
{}^{W}\hat{\mathbf v}_{C,k}
&=0.65\,{}^{W}\hat{\mathbf v}_{C,k-1}+0.35\,\bar{\mathbf v}_k.
\end{aligned}
\tag{24}
$$

A pose is accepted when it is finite, the camera has positive world height
(${}^{W}\hat p_{C,z}>0$), and

$$
e_{\mathrm{rms}}\leq\tau_{\mathrm{reproj}}.
\tag{25}
$$

For the supplied maps $z_0=0$, so the positive-height test is the
above-marker-plane test. The IPPE hypothesis filter additionally enforces
${}^{W}\hat p_{C,z}>z_0$ explicitly.

The shared attitude is usable only if it is valid and either carries no
positive timestamp or satisfies

$$
|t_k-t_q|\leq\tau_q.
\tag{26}
$$

The pipeline declares itself lost after more than $N_{\mathrm{lost}}$
consecutive frames without an accepted pose. HyperGrid tracking is declared
only after $N_{\mathrm{confirm}}$ accepted HyperGrid frames.

The controller's conservative acquisition height is

$$
h_{\mathrm{acq}}
=1.10\,(2s_g)\max\!\left(\frac{f_x}{W_{\mathrm{px}}},
\frac{f_y}{H_{\mathrm{px}}}\right).
\tag{27}
$$

This is the height used to obtain a field of view spanning a $2\times2$
lattice footprint with a 10% margin.

## 9. Published-pose selection

Let ${}^{W}\hat{\mathbf p}^{SA}_k$ and ${}^{W}\hat{\mathbf p}^{PnP}_k$ be
the corrected drone positions of the two techniques. Their disagreement
$\mathbf d_k={}^{W}\hat{\mathbf p}^{PnP}_k-{}^{W}\hat{\mathbf p}^{SA}_k$ is
smoothed only over frames whose PnP subset passes the exit gate:

$$
\bar{\mathbf d}_k=\bar{\mathbf d}_{k-1}+\alpha(\mathbf d_k-\bar{\mathbf d}_{k-1}),
\qquad
\sigma^2_k=(1-\alpha)\left(\sigma^2_{k-1}+\alpha\lVert\mathbf d_k-\bar{\mathbf d}_{k-1}\rVert^2\right).
\tag{25}
$$

The published position is the selected technique $m_k$ plus an offset
$\mathbf o_k$:
${}^{W}\mathbf p^{pub}_k={}^{W}\hat{\mathbf p}^{m_k}_k+\mathbf o_k$.
When the selection changes from technique $a$ to technique $b$ on frame $k$,
the offset absorbs the change. Entry to PnP uses the exact
difference, because both poses qualify on that frame. A release uses
$\bar{\mathbf d}$, because the releasing frame is degraded:

$$
\mathbf o_k\leftarrow\mathbf o_k+{}^{W}\hat{\mathbf p}^{SA}_k-{}^{W}\hat{\mathbf p}^{PnP}_k
\;(SA\to PnP),
\qquad
\mathbf o_k\leftarrow\mathbf o_k+\bar{\mathbf d}_{k}
\;(PnP\to SA).
\tag{26}
$$

Between changes, the horizontal and vertical parts of $\mathbf o$ shrink
toward zero by at most $v_{xy}\Delta t$ and $v_z\Delta t$. The published
stream is therefore continuous and converges to the selected technique at a
bounded rate.

## 10. Pipeline summary

The estimator sequence is

$$
I_k
\longrightarrow \{\mathbf z_{j,k}\}
\longrightarrow \{(\mathbf z_i,{}^{W}\mathbf p_{P_i})\}
\longrightarrow
\begin{cases}
\text{IPPE+LM (16)},&\text{bootstrap/diagnostic},\\
\text{known-attitude LS (19)},&\text{high-rate tracking},
\end{cases}
\longrightarrow
({}^{W}\hat{\mathbf p}_B,{}^{W}\hat{\mathbf q}_B).
$$

There is no internal EKF, covariance propagation, or sensor fusion in the
localizer. Its temporal state is limited to blink history, the last accepted
camera pose, and the filtered velocity prior in (23)--(24).
