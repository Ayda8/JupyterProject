# Pathfinding Lab — JupyterProject

![Pathfinding Lab — classical AI and algorithms](docs/branding/hero.svg)

An educational Python/Pygame desktop prototype for exploring grid-based search algorithms, obstacles, waypoints and animated routes. Part of [Aida Kabiri's engineering portfolio](https://github.com/Ayda8).

## Algorithms

| Algorithm | Search strategy |
| --- | --- |
| A* | Cost plus heuristic |
| Dijkstra | Lowest accumulated cost |
| BFS | Breadth-first exploration |
| DFS | Depth-first exploration |
| Greedy Best-First | Heuristic-driven exploration |
| Bidirectional | Search from both endpoints |

These are implemented in source; correctness and optimality have not yet been independently verified.

## Run locally

Use Python 3 with a desktop display and Pygame.

```sh
python -m pip install -r requirements.txt
python ai-algoritms/algoritms.py
```

The application starts in an ocean environment. Press 1–6 to select an algorithm, Space to start, C to clear the path, M to generate a maze, Escape to reset, and E to switch between city and jungle (the current toggle does not return to ocean).

## Architecture

```mermaid
flowchart LR
  Visualizer --> Grid
  Grid --> Node
  Visualizer --> PathfindingAlgorithm
  PathfindingAlgorithm --> Grid
  Visualizer --> SnakeInBoat
```

The grid and node model, six search implementations, rendering, input handling and animation currently share one Python module. The sample notebook is an IDE-generated Hello World example, not an analytical experiment.

## Engineering roadmap

1. Separate search algorithms from Pygame rendering.
2. Fix unreachable waypoint segments: the current fallback appends the destination even when no route is found.
3. Add deterministic tests for reachable and unreachable grids, path adjacency and optimality where applicable.
4. Verify visited-node counts and path-length metrics.
5. Add reproducible benchmark notebooks and documented environment versions.
6. Capture real application screenshots and add CI.

## Scope

This is a classical search visualization prototype, not a trained machine-learning model or a validated routing engine. The application has not been executed as part of this documentation update. The banner is an illustrative grid, not a screenshot or benchmark result.
