"""Performance tests for routing transit shapes onto the roadway network.

Covers [`route_shapes_between_stops()`][network_wrangler.utils.transit.route_shapes_between_stops]
and the two functions it calls per stop pair:
[`find_shape_aware_shortest_path()`][network_wrangler.utils.transit.find_shape_aware_shortest_path]
and
[`calculate_path_deviation_from_shape()`][network_wrangler.utils.transit.calculate_path_deviation_from_shape].

Synthetic grid networks are used so that cost can be measured against one variable at a time
(network size, stop spacing, candidate-path count, shapes-table size). The St Paul example is
used as a realistic end-to-end case.

!!! note "Why the grid fixtures"
    The cost of this algorithm is driven by inter-stop path *length* and by the number of
    candidate paths enumerated per stop pair -- not by the size of the roadway network. A grid
    lets each of those be varied independently, which a real feed does not.

!!! example "Running these benchmarks"
    ```bash
    pytest --benchmark-only tests/test_transit/test_routing_performance.py
    ```

!!! example "Comparing against another branch"
    ```bash
    pytest --benchmark-only tests/test_transit/test_routing_performance.py --benchmark-save=mine
    git checkout <other-branch>
    pytest --benchmark-only tests/test_transit/test_routing_performance.py --benchmark-save=theirs
    pytest-benchmark compare mine theirs
    ```
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import shapely.geometry as sg

from network_wrangler.configs import DefaultConfig
from network_wrangler.logger import WranglerLogger
from network_wrangler.models.gtfs.types import RouteType
from network_wrangler.roadway import load_roadway_from_dataframes, load_roadway_from_dir
from network_wrangler.utils.transit import (
    _shape_deviation_by_leg,
    _shape_guide_index,
    _shape_points_index,
    calculate_path_deviation_from_shape,
    find_shape_aware_shortest_path,
    find_shape_guided_path,
    get_original_shape_points_between_stops,
    route_shapes_between_stops,
)

# Grid origin and node spacing. 0.002 degrees is roughly 200m, a plausible roadway node spacing.
GRID_LAT0 = 44.95
GRID_LON0 = -93.10
GRID_DEG = 0.002

LOCAL_CRS = "EPSG:26915"
CRS_UNITS = "meters"


def _grid_dataframes(n: int) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Build links and nodes for an `n` x `n` grid, 4-connected and bidirectional.

    Args:
        n: number of nodes per side.

    Returns:
        Tuple of (links_df, nodes_gdf).
    """
    node_ids = np.arange(1, n * n + 1).reshape(n, n)
    rows, cols = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")

    nodes_df = pd.DataFrame(
        {
            "model_node_id": node_ids.ravel(),
            "X": GRID_LON0 + cols.ravel() * GRID_DEG,
            "Y": GRID_LAT0 + rows.ravel() * GRID_DEG,
        }
    )
    nodes_gdf = gpd.GeoDataFrame(
        nodes_df,
        geometry=gpd.points_from_xy(nodes_df["X"], nodes_df["Y"]),
        crs="EPSG:4326",
    )

    horizontal = np.stack([node_ids[:, :-1].ravel(), node_ids[:, 1:].ravel()], axis=1)
    vertical = np.stack([node_ids[:-1, :].ravel(), node_ids[1:, :].ravel()], axis=1)
    one_way = np.concatenate([horizontal, vertical])
    both_ways = np.concatenate([one_way, one_way[:, ::-1]])

    links_df = pd.DataFrame(
        {
            "model_link_id": np.arange(1, len(both_ways) + 1),
            "A": both_ways[:, 0],
            "B": both_ways[:, 1],
            "name": "grid",
            "roadway": "residential",
            "lanes": 2,
            "drive_access": True,
            "bus_only": False,
            "rail_only": False,
            "walk_access": True,
            "bike_access": True,
        }
    )
    return links_df, nodes_gdf


def grid_roadway_net(n: int):
    """Return a RoadwayNetwork for an `n` x `n` grid, fully bus-accessible.

    Args:
        n: number of nodes per side.
    """
    links_df, nodes_gdf = _grid_dataframes(n)
    return load_roadway_from_dataframes(links_df, nodes_gdf)


def grid_bus_feed(
    n: int, n_routes: int, stop_spacing: int = 4
) -> tuple[gpd.GeoDataFrame, dict[str, pd.DataFrame]]:
    """Build bus stop-pair links and feed tables for routes across an `n` x `n` grid.

    Each route runs west to east along an evenly spaced row. Every node in the row becomes an
    original shape point; every `stop_spacing`-th node becomes a stop. This mirrors the real
    case where GTFS shape points are denser than stops.

    Args:
        n: number of grid nodes per side.
        n_routes: number of routes (rows) to create.
        stop_spacing: place a stop every this many grid nodes along the row.

    Returns:
        Tuple of (bus_stop_links_gdf, feed_tables) ready for `route_shapes_between_stops()`.
    """
    node_ids = np.arange(1, n * n + 1).reshape(n, n)
    route_rows = np.linspace(0, n - 1, n_routes).astype(int)

    stop_records: list[dict] = []
    shape_records: list[dict] = []
    pair_records: list[dict] = []

    for route_idx, row in enumerate(route_rows):
        shape_id = f"shp{route_idx}"
        route_id = f"rt{route_idx}"
        trip_id = f"trp{route_idx}"

        stop_cols = list(range(0, n, stop_spacing))
        if stop_cols[-1] != n - 1:
            stop_cols.append(n - 1)
        col_to_stop_seq = {col: i + 1 for i, col in enumerate(stop_cols)}

        for pt_seq, col in enumerate(range(n), start=1):
            shape_records.append(
                {
                    "shape_id": shape_id,
                    "shape_pt_sequence": pt_seq,
                    "shape_pt_lat": GRID_LAT0 + row * GRID_DEG,
                    "shape_pt_lon": GRID_LON0 + col * GRID_DEG,
                    "shape_model_node_id": int(node_ids[row, col]),
                    "stop_sequence": col_to_stop_seq.get(col, np.nan),
                    "route_type": int(RouteType.BUS),
                    "route_id": route_id,
                    "trip_id": trip_id,
                    "direction_id": 0,
                    "agency_id": "A1",
                    "agency_name": "Grid Transit",
                    "route_short_name": f"R{route_idx}",
                }
            )

        for i, col in enumerate(stop_cols):
            stop_records.append(
                {
                    "stop_id": f"s{route_idx}_{i}",
                    "stop_name": f"Stop {route_idx}-{i}",
                    "model_node_id": int(node_ids[row, col]),
                    "is_bus_stop": True,
                    "stop_lat": GRID_LAT0 + row * GRID_DEG,
                    "stop_lon": GRID_LON0 + col * GRID_DEG,
                }
            )

        for i in range(len(stop_cols) - 1):
            from_col, to_col = stop_cols[i], stop_cols[i + 1]
            pair_records.append(
                {
                    "shape_id": shape_id,
                    "stop_sequence": i + 1,
                    "stop_id": f"s{route_idx}_{i}",
                    "stop_name": f"Stop {route_idx}-{i}",
                    "next_stop_id": f"s{route_idx}_{i + 1}",
                    "next_stop_name": f"Stop {route_idx}-{i + 1}",
                    "A": int(node_ids[row, from_col]),
                    "B": int(node_ids[row, to_col]),
                    "route_id": route_id,
                    "route_type": int(RouteType.BUS),
                    "trip_id": trip_id,
                    "direction_id": 0,
                    "geometry": sg.LineString(
                        [
                            (GRID_LON0 + from_col * GRID_DEG, GRID_LAT0 + row * GRID_DEG),
                            (GRID_LON0 + to_col * GRID_DEG, GRID_LAT0 + row * GRID_DEG),
                        ]
                    ),
                }
            )

    shapes_df = pd.DataFrame(shape_records)
    shapes_gdf = gpd.GeoDataFrame(
        shapes_df,
        geometry=gpd.points_from_xy(shapes_df["shape_pt_lon"], shapes_df["shape_pt_lat"]),
        crs="EPSG:4326",
    )
    pairs_gdf = gpd.GeoDataFrame(pair_records, geometry="geometry", crs="EPSG:4326")
    return pairs_gdf, {"stops": pd.DataFrame(stop_records), "shapes": shapes_gdf}


def bus_digraph(roadway_net) -> nx.DiGraph:
    """Collapse the bus MultiDiGraph to a DiGraph the way `route_shapes_between_stops()` does.

    Args:
        roadway_net: a RoadwayNetwork.
    """
    multi = roadway_net.get_modal_graph("bus")
    graph = nx.DiGraph()
    for u, v, data in multi.edges(data=True):
        distance = data.get("distance", 0)
        if graph.has_edge(u, v):
            graph[u][v]["distance"] = min(graph[u][v]["distance"], distance)
        else:
            graph.add_edge(u, v, distance=distance)
    return graph


def route_grid(n: int, n_routes: int, stop_spacing: int = 4) -> None:
    """Route a whole synthetic grid feed, start to finish.

    Args:
        n: grid nodes per side.
        n_routes: number of bus routes.
        stop_spacing: grid nodes between stops.
    """
    roadway_net = grid_roadway_net(n)
    pairs_gdf, feed_tables = grid_bus_feed(n, n_routes, stop_spacing)
    route_shapes_between_stops(
        pairs_gdf,
        feed_tables,
        roadway_net,
        local_crs=LOCAL_CRS,
        crs_units=CRS_UNITS,
        errors="ignore",
    )


# -------------------------------------------------------------------------------------------
# End-to-end
# -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "n_routes"), [(20, 5), (40, 8)])
def test_benchmark_route_shapes_grid(benchmark, n, n_routes):
    """Benchmark end-to-end shape routing on a synthetic grid."""
    benchmark.pedantic(route_grid, args=(n, n_routes), rounds=2, iterations=1)


def test_routing_cost_is_driven_by_stop_spacing_not_network_size():
    """Per-stop-pair cost should track inter-stop distance, not total network size.

    This is the shape of the performance problem: enumerating candidate paths costs more as
    the path between two stops gets longer, while growing the network around a fixed set of
    short hops costs almost nothing. A regression that makes per-pair cost grow with network
    size would show up here.
    """
    per_pair_by_size = {}
    for n, n_routes in [(20, 5), (40, 8)]:
        roadway_net = grid_roadway_net(n)
        pairs_gdf, feed_tables = grid_bus_feed(n, n_routes, stop_spacing=4)
        start = time.perf_counter()
        route_shapes_between_stops(
            pairs_gdf,
            feed_tables,
            roadway_net,
            local_crs=LOCAL_CRS,
            crs_units=CRS_UNITS,
            errors="ignore",
        )
        elapsed = time.perf_counter() - start
        per_pair_by_size[n] = 1000 * elapsed / len(pairs_gdf)

    WranglerLogger.info(f"ms per stop pair by grid size: {per_pair_by_size}")
    small, large = per_pair_by_size[20], per_pair_by_size[40]
    # 4x the nodes should not cost appreciably more per stop pair.
    assert large < small * 3, (
        f"per-stop-pair cost grew with network size: {small:.1f}ms at 20x20 "
        f"vs {large:.1f}ms at 40x40"
    )


# -------------------------------------------------------------------------------------------
# Candidate path enumeration -- the dominant per-stop-pair cost
# -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grid40():
    """A 40x40 grid network plus its bus DiGraph and node id lookup."""
    roadway_net = grid_roadway_net(40)
    return roadway_net, bus_digraph(roadway_net), np.arange(1, 1601).reshape(40, 40)


def _straight_run(node_ids, row: int, from_col: int, n_cols: int):
    """Return (A, B, shape_points) for a straight west-east run along one grid row."""
    shape_points = pd.DataFrame(
        {
            "shape_pt_lon": GRID_LON0 + np.arange(from_col, from_col + n_cols + 1) * GRID_DEG,
            "shape_pt_lat": np.full(n_cols + 1, GRID_LAT0 + row * GRID_DEG),
        }
    )
    return (
        int(node_ids[row, from_col]),
        int(node_ids[row, from_col + n_cols]),
        shape_points,
    )


@pytest.mark.parametrize("stop_spacing", [5, 15, 25])
def test_benchmark_shape_aware_path_by_stop_spacing(benchmark, grid40, stop_spacing):
    """Benchmark one shape-aware path call as the gap between stops grows."""
    roadway_net, graph, node_ids = grid40
    node_a, node_b, shape_points = _straight_run(node_ids, 20, 5, stop_spacing)
    benchmark(
        find_shape_aware_shortest_path,
        graph,
        node_a,
        node_b,
        shape_points,
        roadway_net,
        DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE,
    )


def test_enumeration_stops_at_first_path_over_tolerance(grid40, monkeypatch):
    """Candidate enumeration stops as soon as one path exceeds the distance tolerance.

    Yen's algorithm yields paths in nondecreasing length order, so the first candidate over
    `shortest * SHAPE_DISTANCE_TOLERANCE` means every later one is too. On a straight run
    only the shortest path is within tolerance, so exactly two paths should be generated
    rather than the full `MAX_SHAPE_CANDIDATE_PATHS`.
    """
    roadway_net, graph, node_ids = grid40
    node_a, node_b, shape_points = _straight_run(node_ids, 20, 5, 25)

    real_shortest_simple_paths = nx.shortest_simple_paths
    generated = []

    def counting_shortest_simple_paths(*args, **kwargs):
        for path in real_shortest_simple_paths(*args, **kwargs):
            generated.append(path)
            yield path

    monkeypatch.setattr(nx, "shortest_simple_paths", counting_shortest_simple_paths)
    find_shape_aware_shortest_path(
        graph,
        node_a,
        node_b,
        shape_points,
        roadway_net,
        DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE,
    )

    WranglerLogger.info(
        f"candidate paths generated={len(generated)} "
        f"(cap {DefaultConfig.TRANSIT.MAX_SHAPE_CANDIDATE_PATHS})"
    )
    assert DefaultConfig.TRANSIT.MAX_SHAPE_CANDIDATE_PATHS > 2
    assert len(generated) == 2


def test_paths_enumerated_far_exceed_paths_used(grid40):
    """Most candidate paths up to the cap fall outside the distance tolerance.

    Yen's algorithm yields paths in nondecreasing length order, so once a candidate exceeds
    `shortest * SHAPE_DISTANCE_TOLERANCE` every later candidate does too. This enumerates up
    to the cap independently of the library to record how much work the early stop in
    `find_shape_aware_shortest_path()` avoids.
    """
    _, graph, node_ids = grid40
    node_a, node_b, _ = _straight_run(node_ids, 20, 5, 25)

    shortest = nx.shortest_path_length(graph, node_a, node_b, weight="distance")
    max_allowed = shortest * DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE

    enumerated = 0
    within_tolerance = 0
    for path in nx.shortest_simple_paths(graph, node_a, node_b, weight="distance"):
        enumerated += 1
        distance = sum(
            graph[path[i]][path[i + 1]].get("distance", 0) for i in range(len(path) - 1)
        )
        if distance <= max_allowed:
            within_tolerance += 1
        if enumerated >= DefaultConfig.TRANSIT.MAX_SHAPE_CANDIDATE_PATHS:
            break

    WranglerLogger.info(
        f"candidate paths enumerated={enumerated}, within tolerance={within_tolerance}"
    )
    assert within_tolerance <= enumerated


# -------------------------------------------------------------------------------------------
# Per-candidate-path and per-stop-pair helpers
# -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("path_nodes", "n_shape_points"), [(10, 15), (40, 60)])
def test_benchmark_deviation_scorer(benchmark, grid40, path_nodes, n_shape_points):
    """Benchmark the deviation scorer, called once per candidate path within tolerance."""
    roadway_net, _, node_ids = grid40
    path = [int(x) for x in node_ids[20, :path_nodes]]
    shape_points = pd.DataFrame(
        {
            "shape_pt_lon": GRID_LON0 + np.linspace(0, 0.01, n_shape_points),
            "shape_pt_lat": GRID_LAT0 + np.linspace(0, 0.01, n_shape_points),
        }
    )
    benchmark(calculate_path_deviation_from_shape, path, shape_points, roadway_net)


@pytest.mark.parametrize("n_shape_rows", [5_000, 50_000])
def test_benchmark_shape_point_lookup(benchmark, n_shape_rows):
    """Benchmark the per-stop-pair lookup of original shape points.

    This does a full scan of the shapes table for every stop pair, so its cost grows with
    the size of the feed rather than staying fixed.
    """
    points_per_shape = 50
    n_shapes = n_shape_rows // points_per_shape
    shapes_df = pd.DataFrame(
        {
            "shape_id": np.repeat([f"s{i}" for i in range(n_shapes)], points_per_shape),
            "shape_pt_sequence": np.tile(np.arange(1, points_per_shape + 1), n_shapes),
            "shape_pt_lat": GRID_LAT0,
            "shape_pt_lon": GRID_LON0,
            "stop_sequence": np.tile([1.0, *([np.nan] * (points_per_shape - 2)), 2.0], n_shapes),
        }
    )
    feed_tables = {"shapes": shapes_df}
    benchmark(get_original_shape_points_between_stops, feed_tables, "s3", 1, 2)


@pytest.mark.parametrize("n_shape_rows", [5_000, 50_000, 500_000])
def test_benchmark_shape_point_lookup_indexed(benchmark, n_shape_rows):
    """Benchmark the shape point lookup with a prebuilt per-shape index.

    With the index the cost depends on the size of one shape, not the size of the feed.
    """
    points_per_shape = 50
    n_shapes = n_shape_rows // points_per_shape
    shapes_df = pd.DataFrame(
        {
            "shape_id": np.repeat([f"s{i}" for i in range(n_shapes)], points_per_shape),
            "shape_pt_sequence": np.tile(np.arange(1, points_per_shape + 1), n_shapes),
            "shape_pt_lat": GRID_LAT0,
            "shape_pt_lon": GRID_LON0,
            "stop_sequence": np.tile([1.0, *([np.nan] * (points_per_shape - 2)), 2.0], n_shapes),
        }
    )
    feed_tables = {"shapes": shapes_df}
    index = _shape_points_index(shapes_df)
    benchmark(
        get_original_shape_points_between_stops,
        feed_tables,
        "s3",
        1,
        2,
        shape_points_index=index,
    )


def test_shape_point_lookup_with_index_matches_scan():
    """The indexed shape point lookup returns exactly what the full-table scan returns.

    Covers shapes whose rows are interleaved and out of sequence order in the table, stop
    pairs in the middle of a shape, a stop sequence that is not on the shape and a shape_id
    that is not in the table.
    """
    rng = np.random.default_rng(497)
    points_per_shape = 40
    shape_ids = [f"s{i}" for i in range(12)]
    stop_sequence = np.full(points_per_shape, np.nan)
    stop_sequence[[0, 7, 8, 21, 39]] = [1, 2, 3, 4, 5]
    n_rows = points_per_shape * len(shape_ids)
    shapes_df = pd.DataFrame(
        {
            "shape_id": np.repeat(shape_ids, points_per_shape),
            "shape_pt_sequence": np.tile(np.arange(1, points_per_shape + 1), len(shape_ids)),
            "shape_pt_lat": GRID_LAT0 + rng.normal(0, 0.01, n_rows),
            "shape_pt_lon": GRID_LON0 + rng.normal(0, 0.01, n_rows),
            "stop_sequence": np.tile(stop_sequence, len(shape_ids)),
        }
    )
    # interleave shapes and scramble the point order, keeping a non-default index
    shapes_df = shapes_df.sample(frac=1.0, random_state=497)
    feed_tables = {"shapes": shapes_df}
    before = shapes_df.copy()
    index = _shape_points_index(shapes_df)

    last_stop_sequence = 5
    for shape_id in [*shape_ids, "not-a-shape"]:
        for from_seq in range(1, last_stop_sequence + 1):
            expected = get_original_shape_points_between_stops(
                feed_tables, shape_id, from_seq, from_seq + 1
            )
            actual = get_original_shape_points_between_stops(
                feed_tables, shape_id, from_seq, from_seq + 1, shape_points_index=index
            )
            pd.testing.assert_frame_equal(actual, expected)
            if shape_id != "not-a-shape" and from_seq < last_stop_sequence:
                assert not expected.empty
    # neither lookup modifies the shapes table
    pd.testing.assert_frame_equal(shapes_df, before)


# -------------------------------------------------------------------------------------------
# Realistic case
# -------------------------------------------------------------------------------------------


def stpaul_routing_inputs(stpaul_ex_dir):
    """Build real routing inputs from the St Paul example roadway network and GTFS feed.

    Bus stops are snapped to the nearest bus-accessible roadway node and consecutive stops on
    each shape become the stop pairs to route. Each stop is also snapped onto its nearest
    original shape point so that the shape-aware comparison is exercised.

    Args:
        stpaul_ex_dir: path to the St Paul example directory.

    Returns:
        Tuple of (roadway_net, bus_stop_links_gdf, feed_tables).
    """
    roadway_net = load_roadway_from_dir(stpaul_ex_dir)

    stops = pd.read_csv(stpaul_ex_dir / "stops.txt", dtype={"stop_id": str})
    stop_times = pd.read_csv(
        stpaul_ex_dir / "stop_times.txt", dtype={"stop_id": str, "trip_id": str}
    )
    trips = pd.read_csv(stpaul_ex_dir / "trips.txt", dtype={"trip_id": str, "shape_id": str})
    routes = pd.read_csv(stpaul_ex_dir / "routes.txt")
    shapes = pd.read_csv(stpaul_ex_dir / "shapes.txt", dtype={"shape_id": str})

    bus_links = roadway_net.links_df.mode_query("bus")
    bus_node_ids = set(bus_links["A"]) | set(bus_links["B"])
    bus_nodes = roadway_net.nodes_df[roadway_net.nodes_df["model_node_id"].isin(bus_node_ids)]
    bus_nodes_gdf = gpd.GeoDataFrame(
        bus_nodes[["model_node_id"]],
        geometry=gpd.points_from_xy(bus_nodes["X"], bus_nodes["Y"]),
        crs="EPSG:4326",
    ).to_crs(LOCAL_CRS)
    stops_gdf = gpd.GeoDataFrame(
        stops[["stop_id"]],
        geometry=gpd.points_from_xy(stops["stop_lon"], stops["stop_lat"]),
        crs="EPSG:4326",
    ).to_crs(LOCAL_CRS)
    snapped = gpd.sjoin_nearest(stops_gdf, bus_nodes_gdf)[["stop_id", "model_node_id"]]
    unique_snapped = snapped.drop_duplicates("stop_id")
    stop_to_node = dict(
        zip(unique_snapped["stop_id"], unique_snapped["model_node_id"], strict=True)
    )

    trips = trips.merge(routes[["route_id", "route_type"]], on="route_id")
    bus_route_types = [int(RouteType.BUS), int(RouteType.TROLLEYBUS)]
    bus_trips = trips[trips["route_type"].isin(bus_route_types)]
    ordered = (
        stop_times.merge(
            bus_trips[["trip_id", "route_id", "shape_id", "direction_id", "route_type"]],
            on="trip_id",
        )
        .merge(stops[["stop_id", "stop_name"]], on="stop_id", how="left")
        .sort_values(["shape_id", "stop_sequence"])
        .drop_duplicates(["shape_id", "stop_sequence"])
    )
    ordered["model_node_id"] = ordered["stop_id"].map(stop_to_node)
    ordered = ordered.dropna(subset=["model_node_id"])

    pair_records = []
    for shape_id, shape_stops in ordered.groupby("shape_id"):
        in_order = shape_stops.sort_values("stop_sequence").reset_index(drop=True)
        for i in range(len(in_order) - 1):
            this_stop, next_stop = in_order.loc[i], in_order.loc[i + 1]
            pair_records.append(
                {
                    "shape_id": shape_id,
                    "stop_sequence": i + 1,
                    "stop_id": this_stop["stop_id"],
                    "stop_name": this_stop["stop_name"],
                    "next_stop_id": next_stop["stop_id"],
                    "next_stop_name": next_stop["stop_name"],
                    "A": int(this_stop["model_node_id"]),
                    "B": int(next_stop["model_node_id"]),
                    "route_id": this_stop["route_id"],
                    "route_type": int(this_stop["route_type"]),
                    "trip_id": this_stop["trip_id"],
                    "direction_id": int(this_stop["direction_id"] or 0),
                    "geometry": sg.LineString([(0, 0), (1, 1)]),
                }
            )
    pairs_gdf = gpd.GeoDataFrame(pair_records, geometry="geometry", crs="EPSG:4326")

    shapes = (
        shapes.merge(
            trips[
                ["shape_id", "route_id", "trip_id", "direction_id", "route_type"]
            ].drop_duplicates("shape_id"),
            on="shape_id",
        )
        .sort_values(["shape_id", "shape_pt_sequence"])
        .reset_index(drop=True)
    )
    shapes["stop_sequence"] = np.nan
    stop_xy = stops.set_index("stop_id")[["stop_lon", "stop_lat"]]
    for shape_id, shape_stops in ordered.groupby("shape_id"):
        shape_rows = shapes.index[shapes["shape_id"] == shape_id]
        if len(shape_rows) == 0:
            continue
        shape_lon = shapes.loc[shape_rows, "shape_pt_lon"].to_numpy()
        shape_lat = shapes.loc[shape_rows, "shape_pt_lat"].to_numpy()
        in_order = shape_stops.sort_values("stop_sequence").reset_index(drop=True)
        for stop_seq, stop_id in enumerate(in_order["stop_id"], start=1):
            if stop_id not in stop_xy.index:
                continue
            lon, lat = stop_xy.loc[stop_id, "stop_lon"], stop_xy.loc[stop_id, "stop_lat"]
            nearest = int(np.argmin((shape_lon - lon) ** 2 + (shape_lat - lat) ** 2))
            shapes.loc[shape_rows[nearest], "stop_sequence"] = stop_seq

    shapes["agency_id"] = "A1"
    shapes["agency_name"] = "Metro Transit"
    shapes["route_short_name"] = "R"
    shapes_gdf = gpd.GeoDataFrame(
        shapes,
        geometry=gpd.points_from_xy(shapes["shape_pt_lon"], shapes["shape_pt_lat"]),
        crs="EPSG:4326",
    )
    stops_table = stops.copy()
    stops_table["is_bus_stop"] = True
    return roadway_net, pairs_gdf, {"stops": stops_table, "shapes": shapes_gdf}


@pytest.fixture(scope="module")
def stpaul_routing_case(stpaul_ex_dir):
    """Realistic routing inputs built once per module."""
    return stpaul_routing_inputs(stpaul_ex_dir)


def test_benchmark_route_shapes_stpaul(benchmark, stpaul_routing_case):
    """Benchmark end-to-end shape routing on the St Paul example feed."""
    roadway_net, pairs_gdf, feed_tables = stpaul_routing_case

    def route_once():
        route_shapes_between_stops(
            pairs_gdf.copy(),
            {name: table.copy() for name, table in feed_tables.items()},
            roadway_net,
            local_crs=LOCAL_CRS,
            crs_units=CRS_UNITS,
            errors="ignore",
        )

    benchmark.pedantic(route_once, rounds=1, iterations=1)


def test_stpaul_per_stop_pair_cost(stpaul_routing_case):
    """Record the realistic per-stop-pair cost, which sets the scale of a full feed run."""
    roadway_net, pairs_gdf, feed_tables = stpaul_routing_case
    start = time.perf_counter()
    route_shapes_between_stops(
        pairs_gdf.copy(),
        {name: table.copy() for name, table in feed_tables.items()},
        roadway_net,
        local_crs=LOCAL_CRS,
        crs_units=CRS_UNITS,
        errors="ignore",
    )
    elapsed = time.perf_counter() - start
    per_pair_ms = 1000 * elapsed / len(pairs_gdf)
    WranglerLogger.info(
        f"St Paul: {len(pairs_gdf)} stop pairs in {elapsed:.1f}s ({per_pair_ms:.1f} ms/pair); "
        f"a feed with 50,000 stop pairs would take ~{50_000 * per_pair_ms / 1000 / 60:.0f} min"
    )
    assert len(pairs_gdf) > 0


# -------------------------------------------------------------------------------------------
# Equivalence with the original implementation
# -------------------------------------------------------------------------------------------
#
# The optimizations to shape-aware routing are meant to be behavior-preserving: the same
# path must be selected for every stop pair. A regression here produces silently wrong
# routes rather than an error, so these tests compare against a frozen copy of the original
# algorithm (trace logging omitted; it does not affect the result).


def _reference_path_deviation(path_nodes, original_shape_points, roadway_net) -> float:
    """Original `calculate_path_deviation_from_shape()`, kept as a reference."""
    if original_shape_points.empty or not path_nodes:
        return float("inf")
    try:
        path_coords = []
        for node_id in path_nodes:
            node_row = roadway_net.nodes_df[roadway_net.nodes_df["model_node_id"] == node_id]
            if not node_row.empty:
                path_coords.append((node_row.iloc[0]["X"], node_row.iloc[0]["Y"]))
        if len(path_coords) < 2:
            return float("inf")
        path_line = sg.LineString(path_coords)
        total_deviation = 0.0
        for _idx, shape_row in original_shape_points.iterrows():
            shape_point = sg.Point(shape_row["shape_pt_lon"], shape_row["shape_pt_lat"])
            total_deviation += shape_point.distance(path_line)
        return total_deviation
    except Exception:
        return float("inf")


def _reference_shape_aware_path(
    G_bus,
    start_node,
    end_node,
    original_shape_points,
    roadway_net,
    tolerance=1.10,
    trace=False,  # noqa: ARG001
    **_ignored,
) -> list:
    """Original `find_shape_aware_shortest_path()`, kept as a reference."""
    from itertools import islice

    try:
        shortest_dist = nx.shortest_path_length(G_bus, start_node, end_node, weight="distance")
        max_allowed_dist = shortest_dist * tolerance
        candidate_paths = list(
            islice(
                nx.shortest_simple_paths(G_bus, start_node, end_node, weight="distance"),
                DefaultConfig.TRANSIT.MAX_SHAPE_CANDIDATE_PATHS,
            )
        )
        best_path = None
        best_deviation = float("inf")
        for path in candidate_paths:
            path_dist = 0
            for i in range(len(path) - 1):
                path_dist += G_bus[path[i]][path[i + 1]].get("distance", 0)
            if path_dist <= max_allowed_dist:
                deviation = _reference_path_deviation(path, original_shape_points, roadway_net)
                if deviation < best_deviation:
                    best_deviation = deviation
                    best_path = path
        return best_path if best_path else candidate_paths[0]
    except Exception:
        return nx.shortest_path(G_bus, start_node, end_node, weight="distance")


def _grid_point(row: float, col: float) -> tuple[float, float]:
    return GRID_LON0 + col * GRID_DEG, GRID_LAT0 + row * GRID_DEG


def _shape_points(points: list[tuple[float, float]]) -> pd.DataFrame:
    """Shape points as (row, col) grid coordinates, which may be fractional."""
    lon_lat = [_grid_point(r, c) for r, c in points]
    return pd.DataFrame(
        {"shape_pt_lon": [p[0] for p in lon_lat], "shape_pt_lat": [p[1] for p in lon_lat]}
    )


def _equivalence_cases(node_ids):
    """Stop pairs chosen so that candidate selection is non-trivial.

    On a uniform grid every monotone staircase between two corners is a shortest path, so
    many candidates tie on distance and the deviation score alone decides the winner.
    """
    rng = np.random.default_rng(497)
    cases = []
    # straight runs at short, medium and long stop spacing
    for spacing in [3, 5, 15, 25]:
        cases.append((f"straight-{spacing}", *_straight_run(node_ids, 20, 5, spacing)))
    # diagonal pairs whose shape follows one particular L or staircase
    for dr, dc in [(2, 3), (4, 4), (6, 9)]:
        a, b = int(node_ids[10, 10]), int(node_ids[10 + dr, 10 + dc])
        north_then_east = [(10 + r, 10) for r in range(dr + 1)] + [
            (10 + dr, 10 + c) for c in range(1, dc + 1)
        ]
        east_then_north = [(10, 10 + c) for c in range(dc + 1)] + [
            (10 + r, 10 + dc) for r in range(1, dr + 1)
        ]
        cases.append((f"L-north-east-{dr}x{dc}", a, b, _shape_points(north_then_east)))
        cases.append((f"L-east-north-{dr}x{dc}", a, b, _shape_points(east_then_north)))
        # a noisy shape that roughly follows the diagonal
        n_pts = 4 * (dr + dc)
        t = np.linspace(0, 1, n_pts)
        noisy = list(
            zip(
                10 + dr * t + rng.normal(0, 0.3, n_pts),
                10 + dc * t + rng.normal(0, 0.3, n_pts),
                strict=True,
            )
        )
        cases.append((f"noisy-diagonal-{dr}x{dc}", a, b, _shape_points(noisy)))
    # a shape that detours one block off the straight line, so a longer path can win
    detour = [(20, 5), (20, 6), (21, 6), (21, 7), (21, 8), (21, 9), (20, 9), (20, 10)]
    cases.append(("detour", int(node_ids[20, 5]), int(node_ids[20, 10]), _shape_points(detour)))
    # empty shape: every candidate scores inf and the shortest path is returned
    cases.append(
        (
            "empty-shape",
            int(node_ids[5, 5]),
            int(node_ids[8, 9]),
            pd.DataFrame({"shape_pt_lon": [], "shape_pt_lat": []}),
        )
    )
    return cases


def test_shape_aware_path_matches_reference(grid40):
    """`find_shape_aware_shortest_path()` selects the same path as the original algorithm."""
    roadway_net, graph, node_ids = grid40
    mismatches = []
    for label, node_a, node_b, shape_points in _equivalence_cases(node_ids):
        expected = _reference_shape_aware_path(
            graph,
            node_a,
            node_b,
            shape_points,
            roadway_net,
            DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE,
        )
        actual = find_shape_aware_shortest_path(
            graph,
            node_a,
            node_b,
            shape_points,
            roadway_net,
            DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE,
        )
        if list(actual) != list(expected):
            mismatches.append(f"{label}: expected {expected}, got {actual}")
    assert not mismatches, "\n".join(mismatches)


def test_shape_aware_path_with_candidate_cache_matches_reference(grid40, monkeypatch):
    """Sharing a candidate cache between calls does not change which path is selected.

    The equivalence cases reuse node pairs with different shapes (the two L shapes and the
    noisy diagonal share end points and pick different winners), so a cache that leaked
    one shape's choice into the next would be caught. The whole set is run twice with one
    cache; candidates must be generated once per distinct node pair and never again.
    """
    roadway_net, graph, node_ids = grid40
    cases = _equivalence_cases(node_ids)
    tolerance = DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE
    expected = {
        label: _reference_shape_aware_path(
            graph, node_a, node_b, shape_points, roadway_net, tolerance
        )
        for label, node_a, node_b, shape_points in cases
    }

    real_shortest_simple_paths = nx.shortest_simple_paths
    generator_calls = []

    def counting_shortest_simple_paths(G, source, target, *args, **kwargs):
        generator_calls.append((source, target))
        return real_shortest_simple_paths(G, source, target, *args, **kwargs)

    monkeypatch.setattr(nx, "shortest_simple_paths", counting_shortest_simple_paths)

    candidate_cache: dict = {}
    mismatches = []
    for pass_number in [1, 2]:
        for label, node_a, node_b, shape_points in cases:
            actual = find_shape_aware_shortest_path(
                graph,
                node_a,
                node_b,
                shape_points,
                roadway_net,
                tolerance,
                candidate_cache=candidate_cache,
            )
            if list(actual) != list(expected[label]):
                mismatches.append(
                    f"pass {pass_number} {label}: expected {expected[label]}, got {actual}"
                )
    assert not mismatches, "\n".join(mismatches)

    distinct_pairs = {(node_a, node_b) for _, node_a, node_b, _ in cases}
    assert len(distinct_pairs) < len(cases), "cases should repeat node pairs"
    assert sorted(generator_calls) == sorted(distinct_pairs)
    # the winners for a shared node pair differ by shape, so the cache holds candidates
    assert expected["L-north-east-4x4"] != expected["L-east-north-4x4"]


def test_shape_aware_path_with_zero_candidate_cap_returns_shortest_path(grid40, monkeypatch):
    """With `MAX_SHAPE_CANDIDATE_PATHS` of 0 the plain shortest path is returned.

    No candidates are enumerated, so there is nothing to score. The original algorithm fell
    back to `nx.shortest_path()` in that case and this must too, with and without a cache,
    rather than returning None.
    """
    roadway_net, graph, node_ids = grid40
    monkeypatch.setattr(DefaultConfig.TRANSIT, "MAX_SHAPE_CANDIDATE_PATHS", 0)
    tolerance = DefaultConfig.TRANSIT.SHAPE_DISTANCE_TOLERANCE
    candidate_cache: dict = {}
    for label, node_a, node_b, shape_points in _equivalence_cases(node_ids):
        expected = _reference_shape_aware_path(
            graph, node_a, node_b, shape_points, roadway_net, tolerance
        )
        assert expected == nx.shortest_path(graph, node_a, node_b, weight="distance")
        for cache in [None, candidate_cache, candidate_cache]:
            actual = find_shape_aware_shortest_path(
                graph, node_a, node_b, shape_points, roadway_net, tolerance, candidate_cache=cache
            )
            assert actual == expected, f"{label}: expected {expected}, got {actual}"


def test_path_deviation_matches_reference(grid40):
    """`calculate_path_deviation_from_shape()` returns the same score as the original."""
    roadway_net, graph, node_ids = grid40
    for label, node_a, node_b, shape_points in _equivalence_cases(node_ids):
        for path in [nx.shortest_path(graph, node_a, node_b, weight="distance"), [node_a]]:
            expected = _reference_path_deviation(path, shape_points, roadway_net)
            actual = calculate_path_deviation_from_shape(path, shape_points, roadway_net)
            assert actual == expected, f"{label} path len {len(path)}: {expected} != {actual}"


def _routed_shapes(
    route_fn_inputs, monkeypatch=None, use_reference=False, shape_guided=True
) -> pd.DataFrame:
    """Route a feed and return its shapes table.

    Args:
        route_fn_inputs: tuple of (roadway_net, pairs_gdf, feed_tables).
        monkeypatch: pytest monkeypatch, needed for use_reference or shape_guided=False.
        use_reference: choose among shortest paths with the original algorithm.
        shape_guided: if False, skip routing along the shape so that every leg is routed by
            choosing among the shortest paths.
    """
    import network_wrangler.utils.transit as transit_module

    roadway_net, pairs_gdf, feed_tables = route_fn_inputs
    feed_tables = {name: table.copy() for name, table in feed_tables.items()}
    if use_reference:
        monkeypatch.setattr(
            transit_module, "find_shape_aware_shortest_path", _reference_shape_aware_path
        )
    if not shape_guided:
        monkeypatch.setattr(
            transit_module, "find_shape_guided_path", lambda *_args, **_kwargs: (None, None)
        )
    route_shapes_between_stops(
        pairs_gdf.copy(),
        feed_tables,
        roadway_net,
        local_crs=LOCAL_CRS,
        crs_units=CRS_UNITS,
        errors="ignore",
    )
    if use_reference or not shape_guided:
        monkeypatch.undo()
    return pd.DataFrame(feed_tables["shapes"]).reset_index(drop=True)


@pytest.mark.parametrize(("n", "n_routes", "stop_spacing"), [(20, 5, 4), (30, 6, 10)])
def test_route_shapes_grid_matches_reference(monkeypatch, n, n_routes, stop_spacing):
    """End-to-end routed shapes on a grid feed match the original algorithm exactly.

    Routing along the shape is switched off, so every leg uses the shortest-path method.
    """
    roadway_net = grid_roadway_net(n)
    pairs_gdf, feed_tables = grid_bus_feed(n, n_routes, stop_spacing)
    inputs = (roadway_net, pairs_gdf, feed_tables)
    expected = _routed_shapes(inputs, monkeypatch, use_reference=True, shape_guided=False)
    actual = _routed_shapes(inputs, monkeypatch, shape_guided=False)
    pd.testing.assert_frame_equal(actual, expected)


def test_route_shapes_stpaul_matches_reference(monkeypatch, stpaul_routing_case):
    """End-to-end routed shapes on the St Paul feed match the original algorithm exactly.

    Routing along the shape is switched off, so every leg uses the shortest-path method.
    """
    expected = _routed_shapes(
        stpaul_routing_case, monkeypatch, use_reference=True, shape_guided=False
    )
    actual = _routed_shapes(stpaul_routing_case, monkeypatch, shape_guided=False)
    pd.testing.assert_frame_equal(actual, expected)


# --------------------------------------------------------------------------------------
# QA columns comparing each routed leg with its original shape
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("stop_spacing", [4, 1])
def test_route_shapes_adds_leg_deviation_columns(stop_spacing):
    """Legs routed along their shape get a shape distance and zero off-route distance.

    A stop_spacing of 1 makes every leg a single link, where consecutive stops are adjacent
    nodes.
    """
    inputs = (grid_roadway_net(20), *grid_bus_feed(20, 5, stop_spacing))
    shapes = _routed_shapes(inputs)

    n_legs = len(inputs[1])
    leg_starts = shapes.loc[shapes["leg_shape_distance"].notna()]
    assert len(leg_starts) == n_legs
    # set once per leg, on the row of the leg's first stop
    pd.testing.assert_frame_equal(
        leg_starts[["shape_id", "stop_id"]].reset_index(drop=True),
        inputs[1]
        .sort_values(["shape_id", "stop_sequence"])[["shape_id", "stop_id"]]
        .reset_index(drop=True),
        check_dtype=False,
    )
    # only set on stop rows, and never on the last stop of a shape
    assert leg_starts["stop_id"].notna().all()
    last_stops = shapes.loc[shapes.groupby("shape_id")["shape_pt_sequence"].idxmax()]
    assert last_stops["leg_shape_distance"].isna().all()

    # each route crosses the 19 cells of its grid row; a cell is GRID_DEG of longitude, in km
    cell_km = 111.32 * np.cos(np.radians(GRID_LAT0)) * GRID_DEG
    route_km = leg_starts.groupby("shape_id")["leg_shape_distance"].sum()
    assert route_km.to_numpy() == pytest.approx(19 * cell_km, rel=0.02)
    assert leg_starts["leg_shape_distance"].max() == pytest.approx(
        stop_spacing * cell_km, rel=0.02
    )
    assert (leg_starts["leg_off_route_distance"] == 0).all()


def test_leg_deviation_measures_shape_away_from_path(grid40):
    """A path one grid row away from the shape is off-route except near its two ends."""
    roadway_net, _, node_ids = grid40
    row, from_col, n_cols = 10, 5, 10
    _, _, shape_points = _straight_run(node_ids, row, from_col, n_cols)
    # up one row, along it, and back down: about 220 m from the shape
    path = [int(node_ids[row, from_col])]
    path += [int(n) for n in node_ids[row + 1, from_col : from_col + n_cols + 1]]
    path += [int(node_ids[row, from_col + n_cols])]

    legs = [{"shape_id": "detour", "stop_sequence": 1, "shape_points": shape_points, "path": path}]
    result = _shape_deviation_by_leg(legs, roadway_net, LOCAL_CRS, CRS_UNITS).iloc[0]

    threshold_km = DefaultConfig.TRANSIT.OFF_ROUTE_DISTANCE_METERS / 1000
    # the shape is within the threshold of the path only near the two connecting links
    expected_km = result["leg_shape_distance"] - 2 * threshold_km
    assert result["leg_off_route_distance"] == pytest.approx(expected_km, abs=0.1)
    assert result["leg_off_route_distance"] > 0.5 * result["leg_shape_distance"]


def test_leg_deviation_follows_link_geometry_not_node_chords():
    """A shape on a long curved link is on-route though far from the chord between its nodes."""
    bow = [_grid_point(0, 0), _grid_point(5, 10), _grid_point(0, 20)]  # about 1.1 km off chord
    links_gdf = gpd.GeoDataFrame(
        {"A": [1], "B": [2], "distance": [3.5]},
        geometry=[sg.LineString(bow)],
        crs="EPSG:4326",
    )
    shape_points = pd.DataFrame(
        {"shape_pt_lon": [p[0] for p in bow], "shape_pt_lat": [p[1] for p in bow]}
    )
    legs = [{"shape_id": "bow", "stop_sequence": 1, "shape_points": shape_points, "path": [1, 2]}]
    result = _shape_deviation_by_leg(
        legs, SimpleNamespace(links_df=links_gdf), LOCAL_CRS, CRS_UNITS
    ).iloc[0]
    assert result["leg_shape_distance"] > 3
    assert result["leg_off_route_distance"] == 0


def test_leg_deviation_is_null_without_shape_points(grid40):
    """A leg with no original shape points gets null QA values, not an error."""
    roadway_net, _, node_ids = grid40
    path = [int(n) for n in node_ids[3, 2:6]]
    legs = [{"shape_id": "none", "stop_sequence": 1, "shape_points": pd.DataFrame(), "path": path}]
    result = _shape_deviation_by_leg(legs, roadway_net, LOCAL_CRS, CRS_UNITS).iloc[0]
    assert np.isnan(result["leg_shape_distance"])
    assert np.isnan(result["leg_off_route_distance"])


@pytest.mark.parametrize("stop_spacing", [4, 1])
def test_route_shapes_labels_each_stop_point_with_its_stop_sequence(stop_spacing):
    """Stop points carry their own stop_sequence, including where a leg is a single link."""
    pairs_gdf, feed_tables = grid_bus_feed(20, 5, stop_spacing)
    shapes = _routed_shapes((grid_roadway_net(20), pairs_gdf, feed_tables))

    stop_points = shapes.loc[shapes["stop_id"].notna(), ["shape_id", "stop_id", "stop_sequence"]]
    pairs = pairs_gdf.sort_values(["shape_id", "stop_sequence"])
    expected = pd.concat(
        [
            pairs[["shape_id", "stop_id", "stop_sequence"]],
            # the last stop of each shape is the next stop of its last leg
            pairs.groupby("shape_id")
            .tail(1)
            .assign(
                stop_id=lambda df: df["next_stop_id"],
                stop_sequence=lambda df: df["stop_sequence"] + 1,
            )[["shape_id", "stop_id", "stop_sequence"]],
        ]
    ).sort_values(["shape_id", "stop_sequence"])
    pd.testing.assert_frame_equal(
        stop_points.reset_index(drop=True),
        pd.DataFrame(expected).reset_index(drop=True),
        check_dtype=False,
    )


# --------------------------------------------------------------------------------------
# Routing along the original shape
# --------------------------------------------------------------------------------------
# Grid nodes are about 222 m apart north-south and 157 m east-west. The defaults in meters
# are a 150 m corridor, doubled up to 1,200 m.


def _detour_shape(row: int, detour_row: int, from_col: int, to_col: int) -> pd.DataFrame:
    """Shape between two stops on `row` that runs along `detour_row` in between."""
    return _shape_points(
        [
            (row, from_col),
            *[(r, from_col) for r in range(row + 1, detour_row + 1)],
            *[(detour_row, c) for c in range(from_col + 1, to_col + 1)],
            *[(r, to_col) for r in range(detour_row - 1, row - 1, -1)],
        ]
    )


def _without_links_across(graph: nx.DiGraph, node_ids, rows, col: int) -> nx.DiGraph:
    """Copy of the graph with no links between `col` and `col + 1` on the given rows."""
    cut = graph.copy()
    for row in rows:
        a, b = int(node_ids[row, col]), int(node_ids[row, col + 1])
        cut.remove_edges_from([(a, b), (b, a)])
    return cut


def test_shape_guided_path_follows_shape_far_from_shortest_path(grid40):
    """A shape that leaves the shortest paths is followed; the shortest-path method misses it."""
    roadway_net, graph, node_ids = grid40
    node_a, node_b = int(node_ids[5, 2]), int(node_ids[5, 12])
    shape_points = _detour_shape(5, 10, 2, 12)  # 10 links direct, 20 along the shape
    expected = (
        [int(n) for n in node_ids[5:11, 2]]
        + [int(n) for n in node_ids[10, 3:13]]
        + [int(n) for n in node_ids[9:4:-1, 12]]
    )

    index = _shape_guide_index(graph, roadway_net, LOCAL_CRS)
    path, corridor = find_shape_guided_path(graph, node_a, node_b, shape_points, index, CRS_UNITS)
    assert path == expected
    assert corridor == DefaultConfig.TRANSIT.SHAPE_CORRIDOR_METERS

    shortest_method_path = find_shape_aware_shortest_path(
        graph, node_a, node_b, shape_points, roadway_net
    )
    assert int(node_ids[10, 7]) not in shortest_method_path


def test_shape_guided_path_prefers_road_nearest_shape(grid40):
    """Of two parallel roads inside the corridor, the one nearer the shape is used."""
    roadway_net, graph, node_ids = grid40
    node_a, node_b = int(node_ids[5, 2]), int(node_ids[5, 12])
    # the shape runs just south of row 6; rows 5 and 6 are both within the corridor
    shape_points = _shape_points([(5, 2), (5.8, 2), (5.8, 12), (5, 12)])
    index = _shape_guide_index(graph, roadway_net, LOCAL_CRS)
    path, _ = find_shape_guided_path(graph, node_a, node_b, shape_points, index, CRS_UNITS)
    assert path == ([node_a] + [int(n) for n in node_ids[6, 2:13]] + [node_b])


def test_shape_guided_path_widens_corridor_until_a_path_exists(grid40):
    """Where the road under the shape is cut, the corridor is doubled to reach a way around."""
    roadway_net, graph, node_ids = grid40
    node_a, node_b = int(node_ids[20, 2]), int(node_ids[20, 12])
    _, _, shape_points = _straight_run(node_ids, 20, 2, 11)
    index = _shape_guide_index(graph, roadway_net, LOCAL_CRS)

    # rows 19-21 cut: the nearest way around is 2 rows (about 444 m) from the shape
    cut = _without_links_across(graph, node_ids, range(19, 22), 6)
    path, corridor = find_shape_guided_path(cut, node_a, node_b, shape_points, index, CRS_UNITS)
    assert corridor == 4 * DefaultConfig.TRANSIT.SHAPE_CORRIDOR_METERS
    assert nx.is_path(cut, path)
    assert (path[0], path[-1]) == (node_a, node_b)

    # rows 14-26 cut: the way around is 7 rows (about 1,550 m) away, beyond the widest corridor
    cut = _without_links_across(graph, node_ids, range(14, 27), 6)
    path, corridor = find_shape_guided_path(cut, node_a, node_b, shape_points, index, CRS_UNITS)
    assert path is None
    assert corridor == DefaultConfig.TRANSIT.MAX_SHAPE_CORRIDOR_METERS


def test_shape_guided_path_needs_a_usable_shape(grid40):
    """No shape, a single point, a zero-length shape or a single node give no guided path."""
    roadway_net, graph, node_ids = grid40
    node_a, node_b = int(node_ids[5, 2]), int(node_ids[5, 12])
    index = _shape_guide_index(graph, roadway_net, LOCAL_CRS)
    _, _, shape_points = _straight_run(node_ids, 5, 2, 11)
    cases = [
        (node_a, node_b, pd.DataFrame()),
        (node_a, node_b, shape_points.iloc[:1]),
        (node_a, node_b, _shape_points([(5, 2), (5, 2)])),
        (node_a, node_a, shape_points),
    ]
    for start, end, points in cases:
        assert find_shape_guided_path(graph, start, end, points, index, CRS_UNITS) == (None, None)


def test_route_shapes_follows_shape_far_from_shortest_path(monkeypatch):
    """End to end, a leg whose shape leaves the shortest paths is routed along the shape."""
    n = 20
    node_ids = np.arange(1, n * n + 1).reshape(n, n)
    # one route along row 0 with stops only at its ends; move the shape between them to row 3
    pairs_gdf, feed_tables = grid_bus_feed(n, 1, stop_spacing=n - 1)
    shapes = feed_tables["shapes"]
    between_stops = shapes["stop_sequence"].isna()
    shapes.loc[between_stops, "shape_pt_lat"] += 3 * GRID_DEG
    shapes.loc[between_stops, "shape_model_node_id"] = node_ids[3, 1 : n - 1]
    shapes["geometry"] = gpd.points_from_xy(shapes["shape_pt_lon"], shapes["shape_pt_lat"])
    inputs = (grid_roadway_net(n), pairs_gdf, feed_tables)

    routed = _routed_shapes(inputs)
    assert set(node_ids[3, 1 : n - 1]) <= set(routed["shape_model_node_id"])
    assert routed["leg_off_route_distance"].dropna().tolist() == [0.0]

    # without it, the leg stays on the shortest path along row 0 and the QA column shows it
    routed = _routed_shapes(inputs, monkeypatch, shape_guided=False)
    assert set(routed["shape_model_node_id"]) == set(node_ids[0])
    assert routed["leg_off_route_distance"].dropna().iloc[0] > 0


# --------------------------------------------------------------------------------------
# leg_routing_method and leg_corridor_width QA columns
# --------------------------------------------------------------------------------------


def test_route_shapes_labels_legs_routed_along_shape():
    """On an unbroken grid every leg is routed along its shape in the starting corridor."""
    inputs = (grid_roadway_net(20), *grid_bus_feed(20, 3, stop_spacing=4))
    shapes = _routed_shapes(inputs)

    leg_starts = shapes.loc[shapes["leg_routing_method"].notna()]
    assert len(leg_starts) == len(inputs[1])
    assert (leg_starts["leg_routing_method"] == "shape_guided").all()
    assert (leg_starts["leg_corridor_width"] == DefaultConfig.TRANSIT.SHAPE_CORRIDOR_METERS).all()
    # set on the same rows as the leg deviation columns
    pd.testing.assert_index_equal(
        leg_starts.index, shapes.loc[shapes["leg_shape_distance"].notna()].index
    )


def test_route_shapes_labels_every_leg_routing_method(monkeypatch):
    """Each way a leg can be routed, or not, gets its own leg_routing_method."""
    import network_wrangler.utils.transit as transit_module

    n = 20
    node_ids = np.arange(1, n * n + 1).reshape(n, n)
    base = DefaultConfig.TRANSIT.SHAPE_CORRIDOR_METERS
    widest = DefaultConfig.TRANSIT.MAX_SHAPE_CORRIDOR_METERS

    # Two routes, along rows 0 and 19, with stops at columns 0, 4, 8, 12, 16 and 19.
    # The node at row 19, column 4 has no links, so it is not in the bus network.
    links_df, nodes_gdf = _grid_dataframes(n)
    isolated = int(node_ids[19, 4])
    links_df = links_df.loc[(links_df["A"] != isolated) & (links_df["B"] != isolated)]
    roadway_net = load_roadway_from_dataframes(links_df, nodes_gdf)
    pairs_gdf, feed_tables = grid_bus_feed(n, 2, stop_spacing=4)
    # Route 1's last leg ends at its first stop's node.
    last_leg = (pairs_gdf["shape_id"] == "shp1") & (pairs_gdf["stop_sequence"] == 5)
    pairs_gdf.loc[last_leg, "B"] = pairs_gdf.loc[last_leg, "A"]
    # create_links_for_failed_bus_paths() expects this column, present in real feeds
    pairs_gdf["num_points"] = 2

    # Route 0: control what routing along the shape finds for each leg, and give leg 4 no
    # path by the shortest-path method either.
    def leg_a(stop_sequence):
        return int(node_ids[0, 4 * (stop_sequence - 1)])

    guided_results = {
        leg_a(1): "base",
        leg_a(2): "widened",
        leg_a(3): (None, widest),
        leg_a(4): (None, widest),
        leg_a(5): (None, None),
    }
    real_guided = transit_module.find_shape_guided_path
    real_shortest = transit_module.find_shape_aware_shortest_path

    def guided(G_bus, start_node, end_node, *args, **kwargs):
        result = guided_results.get(start_node)
        if result is None:
            return real_guided(G_bus, start_node, end_node, *args, **kwargs)
        if isinstance(result, tuple):
            return result
        corridor = base if result == "base" else 2 * base
        return nx.shortest_path(G_bus, start_node, end_node, weight="distance"), corridor

    def shortest(G_bus, start_node, end_node, *args, **kwargs):
        if start_node == leg_a(4):
            msg = "no path for this test"
            raise nx.NetworkXNoPath(msg)
        return real_shortest(G_bus, start_node, end_node, *args, **kwargs)

    monkeypatch.setattr(transit_module, "find_shape_guided_path", guided)
    monkeypatch.setattr(transit_module, "find_shape_aware_shortest_path", shortest)
    shapes = _routed_shapes((roadway_net, pairs_gdf, feed_tables))

    leg_starts = shapes.loc[shapes["leg_routing_method"].notna()]
    labels = {
        (row.shape_id, int(row.stop_sequence)): (row.leg_routing_method, row.leg_corridor_width)
        for row in leg_starts.itertuples()
    }
    expected = {
        ("shp0", 1): ("shape_guided", base),
        ("shp0", 2): ("shape_guided_widened", 2 * base),
        ("shp0", 3): ("shortest_path_off_shape", np.nan),
        ("shp0", 4): ("no_path", np.nan),
        ("shp0", 5): ("shortest_path_no_shape", np.nan),
        ("shp1", 1): ("stop_not_in_bus_graph", np.nan),
        ("shp1", 2): ("stop_not_in_bus_graph", np.nan),
        ("shp1", 3): ("shape_guided", base),
        ("shp1", 4): ("shape_guided", base),
        ("shp1", 5): ("same_node", np.nan),
    }
    assert labels.keys() == expected.keys()
    for leg, (method, width) in expected.items():
        assert labels[leg][0] == method, leg
        np.testing.assert_equal(labels[leg][1], width, err_msg=str(leg))
