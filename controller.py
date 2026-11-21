"""Choose legal actions from the current immutable world snapshot."""
from heapq import heappop, heappush

from src.api import WorldAction, WorldActionType, WorldSnapshot


_MOVES = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        # Planning is rebuilt from each snapshot, so no stale route becomes
        # authoritative after a rejected or timed action.
        pass

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        current = (state.agent_position.row, state.agent_position.column)
        exit_position = (state.exit_position.row, state.exit_position.column)
        allowed = set(state.allowed_actions)

        if current == exit_position and WorldActionType.EXIT in allowed:
            return WorldAction(WorldActionType.EXIT)

        patrol_ids = {patrol.enemy_id for patrol in state.level.patrols}
        has_patrols = bool(patrol_ids)
        # Rewards are optional, but collecting a worthwhile reward that we are
        # already standing on is safe in a static world and costs one action.
        if not has_patrols and WorldActionType.COLLECT in allowed:
            collected = set(state.collected_artifact_ids)
            for artifact in state.level.artifacts:
                if (artifact.artifact_id not in collected
                        and (artifact.position.row, artifact.position.column) == current
                        and artifact.value > state.deduction_rate
                        and state.turn + 1 < state.max_turns):
                    return WorldAction(WorldActionType.COLLECT, target_id=artifact.artifact_id)

        if has_patrols:
            action = self._plan_with_patrols(state, current, exit_position, allowed, patrol_ids)
        else:
            action = self._plan_static(state, current, exit_position, allowed)
        if action is not None:
            return action

        # This fallback is only used for an unusual unsolvable observation.
        # It still avoids returning malformed output or a known blocked move.
        if WorldActionType.WAIT in allowed and self._safe_wait(state, current, patrol_ids):
            return WorldAction.wait()
        for action_type, row_delta, column_delta in _MOVES:
            if action_type not in allowed:
                continue
            candidate = current[0] + row_delta, current[1] + column_delta
            if state.is_traversable(type(state.agent_position)(*candidate)):
                return WorldAction(action_type)
        return WorldAction.wait()

    @staticmethod
    def _action_path(previous, end_key):
        actions = []
        key = end_key
        while previous[key][0] is not None:
            key, action = previous[key]
            actions.append(action)
        return actions[-1] if actions else None

    @staticmethod
    def _static_enemies(state: WorldSnapshot, defeated: int = 0):
        enemies = tuple(state.level.enemies)
        return enemies

    def _plan_static(self, state: WorldSnapshot, current, exit_position, allowed):
        enemies = self._static_enemies(state)
        defeated_ids = set(state.defeated_enemy_ids)
        initial_mask = sum(1 << index for index, enemy in enumerate(enemies) if enemy.enemy_id in defeated_ids)
        queue = [(0, 0, 0, current, initial_mask)]
        previous = {(current, initial_mask): (None, None)}
        best = {(current, initial_mask): (0, 0)}
        sequence = 0
        while queue:
            cost, steps, _, position, mask = heappop(queue)
            key = position, mask
            if (cost, steps) != best.get(key):
                continue
            if position == exit_position:
                return self._action_path(previous, key)
            if state.turn + steps + 1 >= state.max_turns:
                continue
            occupied = {
                (enemy.position.row, enemy.position.column)
                for index, enemy in enumerate(enemies)
                if not mask & (1 << index)
            }
            for action_type, row_delta, column_delta in _MOVES:
                candidate = position[0] + row_delta, position[1] + column_delta
                if action_type not in allowed or candidate in occupied:
                    continue
                if not state.is_traversable(type(state.agent_position)(*candidate)):
                    continue
                next_key = candidate, mask
                next_value = cost + 1, steps + 1
                if next_value < best.get(next_key, (float("inf"), float("inf"))):
                    best[next_key] = next_value
                    previous[next_key] = key, WorldAction(action_type)
                    sequence += 1
                    heappush(queue, (*next_value, sequence, candidate, mask))
            if WorldActionType.ENGAGE in allowed:
                for index, enemy in enumerate(enemies):
                    enemy_position = enemy.position.row, enemy.position.column
                    if (not mask & (1 << index)
                            and abs(enemy_position[0] - position[0]) + abs(enemy_position[1] - position[1]) == 1):
                        next_mask = mask | (1 << index)
                        next_key = position, next_mask
                        next_value = cost + 1 + enemy.encounter_penalty, steps + 1
                        if next_value < best.get(next_key, (float("inf"), float("inf"))):
                            best[next_key] = next_value
                            previous[next_key] = key, WorldAction(WorldActionType.ENGAGE, target_id=enemy.enemy_id)
                            sequence += 1
                            heappush(queue, (*next_value, sequence, position, next_mask))
        return None

    @staticmethod
    def _patrol_positions(state: WorldSnapshot, turn: int):
        return {
            (patrol.positions[(patrol.initial_phase + turn) % patrol.period].row,
             patrol.positions[(patrol.initial_phase + turn) % patrol.period].column)
            for patrol in state.level.patrols
        }

    def _plan_with_patrols(self, state: WorldSnapshot, current, exit_position, allowed, patrol_ids):
        static_enemies = tuple(enemy for enemy in state.level.enemies if enemy.enemy_id not in patrol_ids)
        defeated_ids = set(state.defeated_enemy_ids)
        initial_mask = sum(1 << index for index, enemy in enumerate(static_enemies)
                           if enemy.enemy_id in defeated_ids)
        horizon = state.deadline_turn if state.deadline_turn is not None else state.max_turns
        start_key = current, initial_mask, state.turn
        queue = [(0, 0, start_key)]
        previous = {start_key: (None, None)}
        sequence = 0
        while queue:
            _, _, key = heappop(queue)
            position, mask, turn = key
            if position == exit_position:
                return self._action_path(previous, key)
            next_turn = turn + 1
            if next_turn >= horizon or next_turn >= state.max_turns:
                continue
            current_patrols = self._patrol_positions(state, turn)
            next_patrols = self._patrol_positions(state, next_turn)
            occupied = {
                (enemy.position.row, enemy.position.column)
                for index, enemy in enumerate(static_enemies)
                if not mask & (1 << index)
            }
            for action_type, row_delta, column_delta in _MOVES:
                candidate = position[0] + row_delta, position[1] + column_delta
                if (action_type not in allowed or candidate in occupied
                        or candidate in current_patrols
                        or candidate in next_patrols
                        or not state.is_traversable(type(state.agent_position)(*candidate))):
                    continue
                next_key = candidate, mask, next_turn
                if next_key not in previous:
                    previous[next_key] = key, WorldAction(action_type)
                    sequence += 1
                    heappush(queue, (next_turn, sequence, next_key))
            if WorldActionType.ENGAGE in allowed and position not in next_patrols:
                for index, enemy in enumerate(static_enemies):
                    enemy_position = enemy.position.row, enemy.position.column
                    if (not mask & (1 << index)
                            and abs(enemy_position[0] - position[0]) + abs(enemy_position[1] - position[1]) == 1):
                        next_key = position, mask | (1 << index), next_turn
                        if next_key not in previous:
                            previous[next_key] = key, WorldAction(WorldActionType.ENGAGE, target_id=enemy.enemy_id)
                            sequence += 1
                            heappush(queue, (next_turn, sequence, next_key))
            if WorldActionType.WAIT in allowed and position not in next_patrols:
                next_key = position, mask, next_turn
                if next_key not in previous:
                    previous[next_key] = key, WorldAction.wait()
                    sequence += 1
                    heappush(queue, (next_turn, sequence, next_key))
        return None

    def _safe_wait(self, state: WorldSnapshot, current, patrol_ids) -> bool:
        if not patrol_ids:
            return True
        return current not in self._patrol_positions(state, state.turn + 1)
