"""Assemble a valid initial level from an injected terrain provider."""
from collections import deque
from random import Random

from src.api import (
    ArtifactDefinition,
    CharacterDefinition,
    EnemyDefinition,
    GenerationFailure,
    LevelDefinition,
    LevelSpecification,
    Position,
    TerrainGeneratorContract,
    TerrainTopology,
)


_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        """Build entities and endpoints without replacing the supplied provider."""
        random = Random(seed ^ 0x51A7)
        terrain = self._terrain_generator.generate_terrain(specification.terrain_spec, seed)
        cells = {
            (row, column)
            for row, symbols in enumerate(terrain.terrain_rows)
            for column, symbol in enumerate(symbols)
            if symbol == "."
        }
        start, exit_position = self._endpoints(cells, specification, random)
        if start is None or exit_position is None:
            raise GenerationFailure("LevelGenerator", "No endpoint pair satisfies the route requirements.")

        placements = self._placements(cells, start, exit_position, specification, random)
        if placements is None:
            raise GenerationFailure("LevelGenerator", "No legal entity placement is available.")
        artifact_positions, enemy_positions = placements

        artifacts = tuple(
            ArtifactDefinition(
                f"artifact-{index}", Position(*position),
                random.randint(specification.artifact_value_min, specification.artifact_value_max),
            )
            for index, position in enumerate(artifact_positions)
        )
        enemies = tuple(
            EnemyDefinition(
                f"enemy-{index}", Position(*position),
                random.randint(specification.enemy_penalty_min, specification.enemy_penalty_max),
            )
            for index, position in enumerate(enemy_positions)
        )
        return LevelDefinition(
            level_id=specification.level_id,
            profile_id=specification.profile_id,
            seed=seed,
            terrain=terrain,
            start=Position(*start),
            exit=Position(*exit_position),
            character=CharacterDefinition(specification.agent_id),
            artifacts=artifacts,
            enemies=enemies,
            patrols=(),
        )

    @staticmethod
    def _neighbors(cells: set[tuple[int, int]], cell: tuple[int, int]):
        row, column = cell
        return tuple(
            (row + row_delta, column + column_delta)
            for row_delta, column_delta in _DELTAS
            if (row + row_delta, column + column_delta) in cells
        )

    def _distances(self, cells: set[tuple[int, int]], start: tuple[int, int]) -> dict[tuple[int, int], int]:
        distances = {start: 0}
        pending = deque([start])
        while pending:
            current = pending.popleft()
            for neighbor in self._neighbors(cells, current):
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    pending.append(neighbor)
        return distances

    def _endpoints(self, cells: set[tuple[int, int]], specification: LevelSpecification,
                   random: Random) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        topology = specification.terrain_spec.topology
        degrees = {cell: len(self._neighbors(cells, cell)) for cell in cells}
        if topology in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH):
            candidates = [cell for cell in sorted(cells) if degrees[cell] == 1]
            if len(candidates) != 2:
                return None, None
            return candidates[0], candidates[1]

        possible = []
        for start in sorted(cells):
            distances = self._distances(cells, start)
            for exit_position in sorted(cells):
                if exit_position <= start:
                    continue
                distance = distances.get(exit_position)
                if distance is None or not specification.min_route_moves <= distance <= specification.max_route_moves:
                    continue
                if topology is TerrainTopology.BRANCHING_TREE and (degrees[start] != 1 or degrees[exit_position] != 1):
                    continue
                if specification.require_alternate_path and not self._two_paths(cells, start, exit_position):
                    continue
                possible.append((distance, start, exit_position))
        if not possible:
            return None, None
        # Prefer a long valid route; it leaves the most room for entity placement
        # and is stable while still varying a tied pair by seed.
        best_distance = max(item[0] for item in possible)
        best = [item for item in possible if item[0] == best_distance]
        _, start, exit_position = best[random.randrange(len(best))]
        if random.randrange(2):
            return exit_position, start
        return start, exit_position

    def _two_paths(self, cells: set[tuple[int, int]], start: tuple[int, int],
                   exit_position: tuple[int, int]) -> bool:
        """Stop a depth-first search after finding two different simple routes."""
        seen = {start}
        found = 0

        def visit(current: tuple[int, int]) -> bool:
            nonlocal found
            if current == exit_position:
                found += 1
                return found >= 2
            for neighbor in self._neighbors(cells, current):
                if neighbor not in seen:
                    seen.add(neighbor)
                    if visit(neighbor):
                        return True
                    seen.remove(neighbor)
            return False

        return visit(start)

    @staticmethod
    def _placements(cells: set[tuple[int, int]], start: tuple[int, int],
                    exit_position: tuple[int, int], specification: LevelSpecification,
                    random: Random):
        available = sorted(cells)
        if not specification.allow_entities_on_endpoints:
            available = [cell for cell in available if cell not in (start, exit_position)]
        else:
            # An enemy is never allowed on the start tile, even when other
            # endpoint placement is permitted.
            available = [cell for cell in available if cell != start]
        if not available and (specification.artifact_count or specification.enemy_count):
            return None
        random.shuffle(available)
        total = specification.artifact_count + specification.enemy_count
        if not specification.allow_entity_overlap and len(available) < total:
            return None
        if specification.allow_entity_overlap:
            selected = [available[index % len(available)] for index in range(total)] if total else []
        else:
            selected = available[:total]
        split = specification.artifact_count
        return selected[:split], selected[split:]
