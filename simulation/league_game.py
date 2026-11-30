"""Goal-only, first-to-seven league games, with persistent scores."""
import json
import time
import numpy as np
from skills_controls import atomic_json


def scored_game(rally, path, game_id, pair, stop=lambda: False, target=7):
    progress = dict(game_id=game_id, pair=list(pair), target=target,
                    scores=[0, 0], rallies=0, outcomes={}, status='playing')
    if path.exists():
        old = json.loads(path.read_text())
        if old.get('game_id') == game_id and old.get('pair') == list(pair):
            progress = old
    def save():
        progress['updated'] = time.time()
        atomic_json(path, progress)
    save()
    while max(progress['scores']) < target:
        if stop():
            save(); return None
        info = rally(progress['rallies'])
        if info is None:
            save(); return None
        outcome = info['outcome']
        progress['outcomes'][outcome] = progress['outcomes'].get(outcome, 0) + 1
        # A simulator fault/forfeit never substitutes for a scored goal.
        if outcome == 'goal' and info.get('winner') in (0, 1):
            progress['scores'][info['winner']] += 1
        progress['rallies'] += 1
        progress['status'] = 'complete' if max(progress['scores']) >= target else 'playing'
        save()
        if outcome == 'goal' or progress['rallies'] % 100 == 0:
            print(f"League game {pair[0]} {progress['scores'][0]} - {progress['scores'][1]} {pair[1]} | first to {target} | rallies {progress['rallies']} | last: {outcome}", flush=True)
    return dict(scores=progress['scores'], winner=int(progress['scores'][1] >= target),
                outcomes=progress['outcomes'], rallies=progress['rallies'], goals_to_win=target)


def cpu_game(env, a, b, seed, path, game_id, pair, stop, render=False):
    previous = getattr(env, 'unlimited_rally', False)
    env.unlimited_rally = True
    def rally(index):
        swap = index % 2
        players = [b, a] if swap else [a, b]
        env.reset(seed=seed + index // 2)
        while True:
            if stop(): return None
            actions = [p.predict(env.observation(side), deterministic=True)[0] for side, p in enumerate(players)]
            _, _, term, trunc, info = env.step_pair(*actions)
            if render:
                env.render()
                if not env.viewer.is_running(): return None
            if term or trunc:
                return {**info, 'winner': None if info['winner'] is None else info['winner'] ^ swap}
    try:
        return scored_game(rally, path, game_id, pair, stop)
    finally:
        env.unlimited_rally = previous


def gpu_game(env, a, b, seed, path, game_id, pair, stop, live=lambda: None):
    # One chronological game: never merge goals from simultaneous alternate games.
    if env.num_envs != 1: raise ValueError('League scoring arena requires one world')
    previous = getattr(env.envs[0], 'unlimited_rally', False)
    env.envs[0].unlimited_rally = True
    def rally(index):
        swap = index % 2
        player, opponent = (b, a) if swap else (a, b)
        env.pool = [opponent]; env._seeds = [seed + index // 2]
        obs = env.reset()
        while True:
            if stop(): return None
            actions = player.predict(obs, deterministic=True)[0]
            obs, _, done, infos = env.step(actions)
            live()
            if done[0]:
                info = infos[0]
                return {**info, 'winner': None if info['winner'] is None else info['winner'] ^ swap}
    try:
        return scored_game(rally, path, game_id, pair, stop)
    finally:
        env.envs[0].unlimited_rally = previous
