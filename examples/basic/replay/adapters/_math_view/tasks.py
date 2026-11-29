"""Declarative display, story, and scale specifications for AlphaApollo-Math tasks."""

from __future__ import annotations

from typing import Any

_TASKS: dict[str, dict[str, Any]] = {
    "euclidean-steiner-scale-suite": {
        "slug": "steiner-scale",
        "type": "steiner",
        "title": "Connect every point with less wire",
        "heading": "Build lower-cost infrastructure networks",
        "intro": "Small geometry improvements compound across every kilometer of a network.",
        "technical_name": "Euclidean Steiner tree construction",
        "application": {
            "sector": "Telecom and utilities",
            "mission": "Plan a lower-cost fiber backbone",
            "story": (
                "A network operator must connect hundreds or thousands of sites and may "
                "place junction boxes wherever they reduce the total cable required."
            ),
            "impact": (
                "The same design pressure appears in fiber, utility corridors, pipelines, "
                "and circuit routing. Even a small percentage reduction can save substantial "
                "material and construction cost at scale."
            ),
            "success": "Every site connected; lower total length wins",
        },
        "baseline": {
            "name": "Terminal-only MST",
            "note": (
                "A minimum spanning tree connects the required sites directly without adding "
                "new junctions. It is a practical reference, not the exact Steiner optimum."
            ),
        },
        "description": (
            "Given terminal coordinates, submit an explicit connected tree with optional "
            "Steiner junctions that minimizes total Euclidean edge length."
        ),
        "workflow": (
            "The solver revises one network optimizer, the verifier checks the submitted "
            "tree, and held-out normalized length guides the next round."
        ),
        "validation": "Connectivity, indexing, and explicit tree structure",
        "evaluation": "Normalized Euclidean tree length",
        "scale_key": "terminal_count",
        "scale_noun": "points",
        "score_label": "normalized tree length",
        "curve_scale": "linear",
        "visual_title": "LIVE SOLUTION GEOMETRY",
        "visual_hint": "Drag to rotate · Scroll to zoom",
        "visual_footer": "TERMINALS + SUBMITTED JUNCTIONS",
    },
    "warehouse-mapf-scale-suite": {
        "slug": "warehouse-mapf",
        "type": "mapf",
        "title": "Move every robot without crashing",
        "heading": "Keep a robotic warehouse moving",
        "intro": "Fleet coordination turns shared aisles into reliable order throughput.",
        "technical_name": "Multi-agent path finding",
        "application": {
            "sector": "Warehouse automation",
            "mission": "Route a dense robot fleet through shared aisles",
            "story": (
                "Hundreds of robots must carry orders between storage and packing stations "
                "without blocking one another, swapping through the same edge, or colliding."
            ),
            "impact": (
                "A stronger planner lets the same building move more orders with fewer traffic "
                "jams, emergency stops, and idle robots."
            ),
            "success": "Every robot arrives collision-free; then finish sooner",
        },
        "baseline": {
            "name": "Independent shortest paths",
            "note": (
                "Round one routes each robot independently. It is fast but ignores fleet-level "
                "conflicts, so improvement is meaningful only if the remaining failures are "
                "shown as well."
            ),
        },
        "description": (
            "Give every robot a legal path to its goal. First remove collisions and "
            "unfinished routes; then reduce how long the fleet takes to finish."
        ),
        "workflow": (
            "The solver revises one fleet planner, the verifier replays every path and "
            "counts coordination failures, and the next round receives the measured debt."
        ),
        "validation": "Legal moves, completed routes, vertex collisions, and edge swaps",
        "evaluation": "Coordination issues, then collision-free makespan",
        "scale_key": "agent_count",
        "scale_noun": "robots",
        "score_label": "coordination issues",
        "curve_scale": "log10",
        "visual_title": "LIVE WAREHOUSE REPLAY",
        "visual_hint": "Robots advance automatically · Scroll to zoom",
        "visual_footer": "STARTS + GOALS + MOVING ROBOTS",
    },
    "non-obtuse-delaunay-mesh": {
        "slug": "non-obtuse-mesh",
        "type": "mesh",
        "title": "Repair the mesh with fewer points",
        "heading": "Prepare geometry for reliable simulation",
        "intro": "Repair poor elements without making the engineering model unnecessarily large.",
        "technical_name": "Non-obtuse Delaunay mesh repair",
        "application": {
            "sector": "Engineering simulation",
            "mission": "Repair a mesh before running physical analysis",
            "story": (
                "Engineers convert parts, terrain, and scanned geometry into triangle meshes "
                "before simulating heat, stress, or flow. Wide triangles must be repaired while "
                "keeping the model compact."
            ),
            "impact": (
                "Poorly shaped elements can degrade numerical behavior, while every added point "
                "increases downstream simulation cost. The useful solution balances both."
            ),
            "success": "Zero wide triangles; fewer repair points break ties",
        },
        "baseline": {
            "name": "No repair points",
            "note": (
                "The original Delaunay mesh is measured before any new points are added. Zero "
                "wide triangles is an exact completion target; minimum point count is not known."
            ),
        },
        "description": (
            "Add freely placed points and retriangulate until no angle exceeds 90 degrees. "
            "A complete repair wins before the number of added points is compared."
        ),
        "workflow": (
            "The solver revises one geometric repair strategy, the verifier rebuilds the "
            "Delaunay mesh, and exact angle measurements guide the next round."
        ),
        "validation": "Finite in-domain points and a valid Delaunay triangulation",
        "evaluation": "Wide triangles first, then added repair points",
        "scale_key": "point_count",
        "scale_noun": "fixed points",
        "score_label": "wide triangles / 100 points",
        "curve_scale": "linear",
        "visual_title": "LIVE TRIANGLE MESH",
        "visual_hint": "Wide triangles are highlighted · Scroll to zoom",
        "visual_footer": "FIXED + FREELY PLACED REPAIR POINTS",
    },
    "flexible-job-shop-scheduling": {
        "slug": "jobshop",
        "type": "jobshop",
        "title": "Finish every job sooner",
        "heading": "Deliver more orders with the same factory",
        "intro": "Better schedules turn machine flexibility into shorter production cycles.",
        "technical_name": "Flexible job-shop scheduling",
        "application": {
            "sector": "Factory operations",
            "mission": "Schedule a flexible production line",
            "story": (
                "Each customer order contains dependent operations, and each operation can run "
                "on only a subset of machines. The factory must assign and time all work without "
                "machine overlap."
            ),
            "impact": (
                "Reducing the final completion time means more orders per shift, less work in "
                "progress, and faster delivery without buying additional equipment."
            ),
            "success": "Every operation is valid; lower factory makespan wins",
        },
        "baseline": {
            "name": "Sequential first-fit",
            "note": (
                "A deterministic greedy scheduler chooses the earliest available eligible "
                "machine. It is a reproducible reference, not a proven optimal schedule."
            ),
        },
        "description": (
            "Choose a machine and start time for every operation while respecting release "
            "times and job order. The schedule with the earliest finish wins."
        ),
        "workflow": (
            "The solver revises one scheduler, the verifier checks machine and precedence "
            "constraints, and measured makespan guides the next round."
        ),
        "validation": "Eligibility, precedence, release times, and machine non-overlap",
        "evaluation": "Schedule makespan",
        "scale_key": "operation_count",
        "scale_noun": "operations",
        "score_label": "makespan",
        "curve_scale": "linear",
        "visual_title": "LIVE FACTORY SCHEDULE",
        "visual_hint": "Each row is a machine · Scroll to zoom time",
        "visual_footer": "OPERATIONS PLACED ON MACHINE ROWS",
    },
    "cgal-feature-remeshing": {
        "slug": "cgal-remeshing",
        "type": "cgal",
        "title": "Improve a 50,000-face surface mesh",
        "heading": "Repair triangle quality without losing the shape",
        "intro": "Each bounded CGAL attempt is measured before it can replace the trusted mesh.",
        "technical_name": "Feature-preserving CGAL surface remeshing",
        "application": {
            "sector": "Geometry processing",
            "mission": "Prepare a scanned surface for reliable simulation",
            "story": (
                "A scanned model contains 50,000 triangles. The task redistributes them to "
                "reduce geometric error and poor elements without changing topology or "
                "damaging sharp features."
            ),
            "impact": (
                "Cleaner surface meshes improve downstream simulation, rendering, and "
                "manufacturing pipelines. A plausible-looking mesh is not enough: every "
                "candidate must pass independent geometric checks."
            ),
            "success": "Preserve legality and shape; lower error, then fewer poor triangles",
        },
        "baseline": {
            "name": "Initialized 50k-face mesh",
            "note": (
                "The initialized CGAL simplification is the retained reference. Every candidate "
                "must preserve the protected shape and topology before its triangle-quality "
                "improvement can be retained."
            ),
        },
        "description": (
            "Choose bounded region, batch, target-scale, and placement controls; submit a "
            "complete 50,000-face candidate that preserves the protected mesh invariants."
        ),
        "workflow": (
            "The solver revises one remeshing strategy, CGAL produces a complete candidate, "
            "and the trusted Verifier independently measures it before retaining or rolling "
            "it back."
        ),
        "validation": (
            "Face budget, connected topology, degeneracy, self-intersection, finite curvature, "
            "and protected-feature drift"
        ),
        "evaluation": "Approximate symmetric surface error, then poor-triangle count",
        "scale_key": "face_budget",
        "scale_noun": "faces",
        "score_label": "poor triangles",
        "curve_scale": "linear",
        "visual_title": "REMESHING DIAGNOSTIC VIEW",
        "visual_hint": "Drag to rotate · Step through all measured attempts",
        "visual_footer": "METRIC-DRIVEN WIREFRAME · RECORDED VALUES ARE AUTHORITATIVE",
    },
    "fixed-material-multiload-topology": {
        "slug": "matlab-topology",
        "type": "topology",
        "title": "Grow a stiffer bridge with fixed material",
        "heading": "Redistribute material across three load cases",
        "intro": (
            "Every round preserves the same material budget while MATLAB re-solves the structure."
        ),
        "technical_name": "Fixed-material multi-load topology optimization",
        "application": {
            "sector": "Structural engineering",
            "mission": "Design a bridge that stays stiff under multiple loads",
            "story": (
                "A bridge deck must withstand a central load, an offset vehicle load, and side "
                "wind without using more than 38 percent of the available material."
            ),
            "impact": (
                "A better material layout reduces deformation without increasing mass, making "
                "the same design budget work harder across competing operating conditions."
            ),
            "success": "Material fixed at 38%; lower weighted compliance wins",
        },
        "baseline": {
            "name": "Uniform density field",
            "note": (
                "The reference spreads all available material uniformly. MATLAB evaluates it "
                "with the same finite-element model used for every retained candidate."
            ),
        },
        "description": (
            "Redistribute a fixed amount of material over a 240 by 80 finite-element grid while "
            "preserving all three load cases and reducing weighted compliance."
        ),
        "workflow": (
            "The Agent directly calls MATLAB to produce each density; the Verifier then "
            "recomputes its metrics and retains only a feasible strict improvement."
        ),
        "validation": "Density bounds, grid shape, three loads, and fixed volume fraction",
        "evaluation": "Weighted compliance under a fixed reference model",
        "scale_key": "element_count",
        "scale_noun": "elements",
        "score_label": "weighted compliance",
        "score_direction": "lower",
        "curve_scale": "linear",
        "visual_title": "LIVE MATERIAL DENSITY",
        "visual_hint": "Bright cells carry more material · Scroll to zoom",
        "visual_footer": "COMPLETE MATLAB DENSITY FIELD",
    },
    "fixed-budget-spectral-network": {
        "slug": "sage-spectral",
        "type": "spectral",
        "title": "Remove weak links without adding edges",
        "heading": "Strengthen a network under a fixed edge budget",
        "intro": "SageMath searches bounded rewires; NumPy independently scores the result.",
        "technical_name": "Fixed-budget spectral graph optimization",
        "application": {
            "sector": "Resilient network design",
            "mission": "Rewire a network so local failures are less likely to split it",
            "story": (
                "Eighty sites must remain connected with exactly 120 links and no overloaded "
                "hub, even when a few structurally weak links fail."
            ),
            "impact": (
                "Higher algebraic connectivity indicates fewer narrow bottlenecks, improving "
                "the network's ability to route around localized failures."
            ),
            "success": "Exactly 120 edges and degree at most five; higher connectivity wins",
        },
        "baseline": {
            "name": "Initial fixed-budget graph",
            "note": (
                "The reference is the complete feasible starting graph. SageMath recomputes its "
                "Laplacian spectrum before any edge swap is accepted."
            ),
        },
        "description": (
            "Rewire an 80-node simple connected graph without changing its 120-edge budget or "
            "maximum-degree constraint, maximizing algebraic connectivity."
        ),
        "workflow": (
            "The Agent directly calls SageMath to search bounded edge swaps; the Verifier "
            "independently recomputes lambda_2 and retains only a feasible improvement."
        ),
        "validation": "Simple connected graph, exact edge budget, and bounded maximum degree",
        "evaluation": "Laplacian algebraic connectivity",
        "scale_key": "node_count",
        "scale_noun": "nodes",
        "score_label": "algebraic connectivity",
        "score_direction": "higher",
        "curve_scale": "linear",
        "visual_title": "LIVE SPECTRAL NETWORK",
        "visual_hint": "Node color follows the Fiedler vector · Scroll to zoom",
        "visual_footer": "COMPLETE SAGEMATH GRAPH STATE",
    },
    "regina-monster-knot-simplification": {
        "slug": "knot-simplification",
        "type": "knot",
        "title": "Untangle a knot with checked local moves",
        "heading": "Simplify topology without trusting the model's claim",
        "intro": (
            "Every retained improvement is replayed by Regina before it becomes the new state."
        ),
        "technical_name": "Reidemeister-move knot diagram simplification",
        "application": {
            "sector": "Computational topology",
            "mission": "Reduce a knot diagram through certified local transformations",
            "story": (
                "A model proposes state-local Reidemeister moves, while an independent "
                "topology engine replays the complete certificate and owns acceptance."
            ),
            "impact": (
                "The pattern demonstrates auditable tool-using search: generation explores, "
                "but deterministic domain software controls validity and best-so-far state."
            ),
            "success": "Preserve the link type; lower crossing count wins",
        },
        "baseline": {
            "name": "Original Monster diagram",
            "note": (
                "The ten-crossing Regina example is the trusted starting state. Every later "
                "diagram is derived from recorded, replayed Reidemeister moves."
            ),
        },
        "description": (
            "Submit a complete knot state and bounded move certificate. The Verifier replays "
            "each move in Regina and retains only a lower-crossing result."
        ),
        "workflow": (
            "Fresh model rounds inspect and transform the retained state; Regina validates the "
            "certificate, records Gauss data, and returns precise revision feedback."
        ),
        "validation": "State digests, component count, move legality, and bounded crossing height",
        "evaluation": "Retained crossing count",
        "scale_key": "initial_crossing_count",
        "scale_noun": "starting crossings",
        "score_label": "crossings",
        "curve_scale": "linear",
        "visual_title": "TRUSTED GAUSS CHORD REPLAY",
        "visual_hint": (
            "Green/large = over · orange/small = under · chevron = other-strand direction"
        ),
        "visual_footer": "+ OVER · − UNDER · › LEFT→RIGHT · ‹ RIGHT→LEFT",
    },
}
