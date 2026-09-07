#import "../template/pset.typ": pset
#import "../template/theme.typ": *

#show: pset.with(
  class: "E0 230: CMO",
  title: "Assignment 1",
  student: "Adheesh Trivedi (SR: 28427)",
  date: datetime.today(),
  subproblems: "1. A."
)

#set enum(numbering: "(a)")
#show enum.item: it => {
  block(it)
}

= Gradient descent and line search mechanics

== Constant step size

We run gradient descent
$x^((k+1)) = x^((k)) - alpha nabla f(x^((k)))$ starting from
$x^((0)) = 0 in RR^5$ with fixed step sizes $alpha in {1, 0.1, 0.05, 0.01}$.

#align(center)[
#table(
  columns: (1fr, ) * 4,
  align: (center, ) * 4,
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header([$alpha$], [Status], [$K$], [$f(bold(x)^((K)))$]),
  [$1.0$], [Diverged], [---], [---],
  [$0.1$], [Converged], [96], [$2.592819$],
  [$0.05$], [Converged], [197], [$2.592819$],
  [$0.01$], [Converged], [1000], [$2.592819$],
)
]

1. $alpha = 0.1$.

2. For an $L$-smooth function (follows Lipschitz inequality),
  gradient descent converges if and only if $alpha < 2/L$,
  where $L$ is the Lipschitz constant.
  Because $alpha = 0.1$ converges while $alpha = 1.0$ diverges,
  the critical threshold satisfies:
  $ 0.1 < frac(2, L) <= 1 => 2 <= L < 20 $
  Hence, the maximum eigenvalue of the Hessian across
  the trajectory satisfies $2 <= lambda_max (nabla^2 f) < 20$,
  given the function is twice differentiable.

3. The algorithm runs at an $O(1/alpha)$ convergence rate,
  increasing iteration counts and oracle queries.
  In flat regions ($norm(nabla f) -> 0$),
  tiny step sizes can cause numerical issues,
  such as numerical stagnation, (floating point errors down to zero).

== Armijo line search ($alpha_text("init") = 1$)

We implement the line search with Armijo condition
$phi(alpha) <= phi(0) + c_1 alpha phi'(0)$ with $c_1 = 10^(-4)$,
contraction factor $rho = 0.5$,
and initial step size $alpha_text("init") = 1$.

#align(center)[
#table(
  columns: (.8fr, 1.6fr, 1.2fr, 1.2fr, 2.4fr),
  align: (center, center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header(
    [$K$], [$f(bold(x)^((K)))$], [`oq2f` Calls],
    [`oq2g` Calls], [Step Sizes $(alpha_0, alpha_1, alpha_2, alpha_3)$]
  ),
  [41], [$2.592819$], [235], [41], [$(.0625, .25, .125, .0625)$],
)
]

== Armijo line search with small step ($alpha_text("init") = 10^-3$)

We rerun Armijo line search with $alpha_text("init") = 10^(-3)$.

#align(center)[
#table(
  columns: (1.2fr, 1.6fr, 1.2fr, 1.2fr, 1.5fr),
  align: (center, center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header(
    [$K$], [$f(bold(x)^((K)))$], [`oq2f` Calls],
    [`oq2g` Calls], [Mean Trials]
  ),
  [10040], [$2.592819$], [30119], [10040], [$0$],
)
]

*Why it fails?*
- Backtracking only decreases $alpha$. It cannot expand $alpha$.
  it rejects steps that are too large,
  but never rejects steps for being too small.
- Because $alpha = 10^(-3)$ is safe already,
  the Armijo condition holds every single time (`trials = 0`).
  The optimizer gets trapped taking microscopic steps of length $10^(-3)$,
  requiring $10040$ iterations to traverse the distance that Run B covers in 41 steps.

#figure(
  image("plots/q1_c_convergence_28427.png", width: 75%),
  caption: [Convergence trajectory comparison between Run B and Run C]
)

== Goldstein Line Search

We implement the two-sided Goldstein line search ($c = 0.25$):
$ phi(0) + (1 - c) alpha phi'(0) <= phi(alpha) <= phi(0) + c alpha phi'(0) $

#align(center)[
#table(
  columns: (1.5fr, 1fr, 1.6fr, 1.5fr, 1.5fr),
  align: (center, center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header([$alpha_text("init")$], [*$K$*], [*$f(bold(x)^((K)))$*], [*`oq2f` Calls*], [*`oq2g` Calls*]),
  [$1.0$], [33], [$2.592819$], [157], [33],
  [$10^(-3)$], [44], [$2.592819$], [381], [44],
)
]

1. The left inequality $phi(0) + (1 - c) alpha phi'(0) <= phi(alpha)$
  enforces a lower bound on $alpha$,
  forcing it to increase when it is too small.
2. In Run C, Armijo accepted $alpha = 10^-3$ unconditionally.
  While in Goldstein, $alpha = 10^-3$ violates the left inequality.
  The algorithm rejects the tiny step and iteratively doubles
  $alpha <- 2 alpha$ until $alpha$ expands sufficiently.
  As a result, Goldstein converges in $44$ iterations instead of 10040.

////////////////////////////////////////////////

= Saddle points and steep valleys

#text(align(center)[*Part I*], size: 18pt)

== Constant step size

We run gradient descent on `oq2A` across four starting points.

#align(center)[
#table(
  columns: (1.3fr, 1.5fr, 1.8fr, 1.6fr, 1fr),
  align: (center, center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header(
    [Step Rule], [Initial $bold(theta)^((0))$],
    [Final $bold(theta)^((K))$], [Final $f(bold(theta)^((K)))$], [$K$]
  ),
  [const $0.05$], [$[0.0, 0.0]$], [$[0.0000, 0.0000]$], [$3.453123$], [1],
  [const $0.05$], [$[0.0, 2.0]$], [$[0.0000, 0.0000]$], [$3.453123$], [105],
  [const $0.05$], [$[10^-4, 0.0]$], [$[1.3632, 0.0000]$], [$1.40 times 10^(-12)$], [42],
  [const $0.05$], [$[-10^-4, 0.0]$], [$[-1.3632, 0.0000]$], [$1.40 times 10^(-12)$], [42],
)
]

== Contour plot of trajectories

#figure(
  image("plots/contour_plot1_28427.png", width: 75%),
  caption: [`oq2A` with gradient descent trajactories from the four starting points.]
)

== Analysis of stationary points

1. The *origin is a saddle point*
  ($nabla f(0,0) = bold(0), f(0,0) = 3.453123$).
  The hyperbolic contour structure tells
  positive curvature along the $theta_2$-axis and
  negative curvature along the $theta_1$-axis.
  Iterate $[0, 2]$ descends along $theta_1 = 0$
  into $(0,0)$ and stops.
2. The function atains two minima at
  $(plus.minus 1.3632, 0.0)$.
3. Perturbations of $plus.minus 10^-4$ break the saddle equilibrium.
  This tells us that the saddle point is unstable.

#pagebreak()

#text(align(center)[*Part II*], size: 18pt)

== Gradient descent

We initialize at $bold(theta)^((0)) = [-3.0, 1.0]$
with termination at $T = 5000$ or $norm(nabla f)_2 < 10^-6$.

#align(center)[
#table(
  columns: (1.8fr, 1.8fr, 1.6fr, 1fr),
  align: (center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header(
    [Step size rule], [$bold(theta)^((T))$],
    [$f(bold(theta)^((T)))$], [$T$]
  ),
  [Constant ($alpha = 0.001$)], [$[1.2426, 1.5204]$], [$0.038182$], [5000],
  [Decaying ($alpha_k = frac(0.0005, sqrt(k+1))$)], [$[-1.0940, 1.3590]$], [$6.464319$], [5000],
)
]

== Gradient descent boosted on valley

Valley entry criterion: $norm(alpha_k nabla f(bold(theta)^((k))))_2 < 2 times 10^-4$.

#align(center)[
#table(
  columns: (2fr, 1.6fr, 1.8fr, 1.6fr),
  align: (center, center, center, center),
  stroke: 0.5pt + border_color,
  fill: (col, row) => if row == 0 { table_background } else { none },
  table.header(
    [Step size rule], [Boost iter $k$],
    [$bold(theta)^((T))$], [Final $f(bold(theta)^((T)))$]
  ),
  [Boosted Constant], [3951], [$[1.4331, 2.0536]$], [$6.17 times 10^-7$],
  [Boosted Decaying], [951], [$[1.1828, 1.3668]$], [$0.065986$],
)
]

== Hessian condition number

#grid(
  columns: (1fr, 1fr),
  gutter: 1em,
  figure(
    image("plots/cond_plot1_constant_28427.png", width: 100%),
    caption: [Condition number (Constant step).]
  ),
  figure(
    image("plots/cond_plot2_decaying_28427.png", width: 100%),
    caption: [Condition number (Decaying step).]
  )
)

In both the runs, the condition number spikes two times.
If the second derivative is large, the function is highly curved.
This means that the function is changing very quickly in that region.
This may cause the algorithm to zig-zag across the valley walls.

== Trajectories

#grid(
  columns: (1fr, 1fr),
  gutter: 1em,
  figure(
    image("plots/contour_plot2_constant_28427.png", width: 100%),
    caption: [Constant step: Standard vs. Boosted.]
  ),
  figure(
    image("plots/contour_plot2_decaying_28427.png", width: 100%),
    caption: [Decaying step: Standard vs. Boosted.]
  )
)