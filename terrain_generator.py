"""Generate connected terrain deterministically for each public topology."""
from random import Random

from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology


_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        # The explicit seed belongs to generate_terrain, so construction has no
        # mutable random state to leak between runs.
        pass

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        """Return one connected floor graph with the requested topology.

        The generation choices use a private seeded PRNG.  That makes a request
        repeatable without relying on process-global random state.
        """
        rows, columns = specification.rows, specification.columns
        minimum, maximum = specification.min_open_tiles, specification.max_open_tiles
        random = Random(seed)

        if specification.topology is TerrainTopology.STRAIGHT_PATH:
            cells = self._straight_path(rows, columns, minimum, maximum, random)
        elif specification.topology is TerrainTopology.BENT_PATH:
            cells = self._bent_path(rows, columns, minimum, maximum, random)
        elif specification.topology is TerrainTopology.BRANCHING_TREE:
            cells = self._branching_tree(rows, columns, minimum, maximum, random)
        else:
            cells = self._general_terrain(
                rows, columns, maximum, random,
                # A 2×2 floor square gives general worlds a useful alternate
                # route whenever the requested dimensions can support one.
                require_cycle=rows >= 2 and columns >= 2 and maximum >= 4,
            )

        if cells is None or not minimum <= len(cells) <= maximum:
            raise GenerationFailure("TerrainGenerator", "Could not build a terrain for the request.")
        return self._terrain(rows, columns, cells)

    @staticmethod
    def _terrain(rows: int, columns: int, cells: set[tuple[int, int]]) -> Terrain:
        return Terrain(tuple(
            "".join("." if (row, column) in cells else "#" for column in range(columns))
            for row in range(rows)
        ))

    @staticmethod
    def _neighbors(rows: int, columns: int, cell: tuple[int, int]):
        row, column = cell
        for row_delta, column_delta in _DELTAS:
            neighbor = row + row_delta, column + column_delta
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < columns:
                yield neighbor

    def _straight_path(self, rows: int, columns: int, minimum: int, maximum: int,
                       random: Random) -> set[tuple[int, int]] | None:
        options = []
        if minimum <= columns:
            options.append("horizontal")
        if minimum <= rows:
            options.append("vertical")
        if not options:
            return None
        orientation = options[random.randrange(len(options))]
        length = min(maximum, columns if orientation == "horizontal" else rows)
        if length < minimum:
            return None
        if orientation == "horizontal":
            row = random.randrange(rows)
            first = random.randrange(columns - length + 1)
            return {(row, column) for column in range(first, first + length)}
        column = random.randrange(columns)
        first = random.randrange(rows - length + 1)
        return {(row, column) for row in range(first, first + length)}

    def _bent_path(self, rows: int, columns: int, minimum: int, maximum: int,
                   random: Random) -> set[tuple[int, int]] | None:
        # An induced path prevents an accidental side-touch from creating a
        # branch or cycle in a BENT_PATH terrain.
        for length in range(maximum, minimum - 1, -1):
            for _ in range(160):
                start = random.randrange(rows), random.randrange(columns)
                path = [start]
                used = {start}
                while len(path) < length:
                    tail = path[-1]
                    choices = [
                        neighbor for neighbor in self._neighbors(rows, columns, tail)
                        if neighbor not in used
                        and sum(adjacent in used for adjacent in self._neighbors(rows, columns, neighbor)) == 1
                    ]
                    if not choices:
                        break
                    next_cell = choices[random.randrange(len(choices))]
                    path.append(next_cell)
                    used.add(next_cell)
                if len(path) == length:
                    used_rows = {row for row, _ in path}
                    used_columns = {column for _, column in path}
                    if len(used_rows) > 1 and len(used_columns) > 1:
                        return used
        return None

    def _branching_tree(self, rows: int, columns: int, minimum: int, maximum: int,
                        random: Random) -> set[tuple[int, int]] | None:
        roots = [
            (row, column)
            for row in range(rows)
            for column in range(columns)
            if sum(1 for _ in self._neighbors(rows, columns, (row, column))) >= 3
        ]
        if not roots:
            return None
        for target in range(maximum, minimum - 1, -1):
            if target < 4:
                continue
            for _ in range(240):
                root = roots[random.randrange(len(roots))]
                cells = {root}
                arms = list(self._neighbors(rows, columns, root))
                random.shuffle(arms)
                cells.update(arms[:3])
                while len(cells) < target:
                    choices = [
                        (row, column)
                        for row in range(rows)
                        for column in range(columns)
                        if (row, column) not in cells
                        and sum(neighbor in cells for neighbor in self._neighbors(rows, columns, (row, column))) == 1
                    ]
                    if not choices:
                        break
                    cells.add(choices[random.randrange(len(choices))])
                if len(cells) == target:
                    return cells
        return None

    def _general_terrain(self, rows: int, columns: int, target: int, random: Random,
                         require_cycle: bool) -> set[tuple[int, int]] | None:
        if target < 1 or target > rows * columns:
            return None
        if require_cycle:
            if rows < 2 or columns < 2 or target < 4:
                return None
            top = random.randrange(rows - 1)
            left = random.randrange(columns - 1)
            cells = {(top, left), (top + 1, left), (top, left + 1), (top + 1, left + 1)}
        else:
            cells = {(random.randrange(rows), random.randrange(columns))}
        while len(cells) < target:
            choices = [
                (row, column)
                for row in range(rows)
                for column in range(columns)
                if (row, column) not in cells
                and any(neighbor in cells for neighbor in self._neighbors(rows, columns, (row, column)))
            ]
            if not choices:
                return None
            cells.add(choices[random.randrange(len(choices))])
        return cells
