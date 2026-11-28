"""Append a timestamped experiment summary, at most once every seven minutes."""

import csv
import json
from datetime import datetime
from pathlib import Path


def main():
    """Summarize completed candidate scores without changing the running experiment."""
    base = Path(__file__).resolve().parent
    root = base / 'tgb_rolling_runs' / 'TPE_features19_20260929'
    state_file = root / 'progress_record_state.json'
    output = root / '实验进度_每7分钟.md'
    now = datetime.now().astimezone()
    previous = json.loads(state_file.read_text(encoding='utf-8')) if state_file.exists() else {}
    complete = (root / 'completion.json').exists()
    if previous.get('complete') or (now.timestamp() - previous.get('timestamp', 0) < 420 and not complete):
        print('Progress already recorded within the last seven minutes.')
        return
    with (root / 'candidate_mean_scores.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    coarse = [row for row in rows if row['stage'] == 'coarse']
    fine = [row for row in rows if row['stage'] == 'fine']
    best = max(rows, key=lambda row: float(row['mean_log_score'])) if rows else None
    completed = {Path(row['cache_dir']).name for row in rows}
    active = []
    for path in sorted((root / 'selection_cache').iterdir()):
        if path.is_dir() and path.name not in completed:
            origins = sorted(int(p.stem.split('_')[-1]) for p in path.glob('origin_*.json'))
            active.append(f"{path.name}：已保存{len(origins)}/24个起点，最新{max(origins) if origins else '尚未保存'}")
    lines = [f"## {now.strftime('%Y-%m-%d %H:%M:%S %z')}", '',
        f"- 状态：{'训练与预测导出完成' if complete else '运行中'}。树试验完成{len(coarse)}/24；状态加密完成{len(fine)}/2。"]
    if best:
        score = float(best['mean_log_score'])
        lines.extend([f"- 当前最佳：trial_{int(best['trial_id']):02d} / {best['stage']}，平均log score={score:.6f}；相对上一轮−2.310344变化{score + 2.3103437485:+.6f}（越大越好）。",
            '- 参数：' + '；'.join(f'{key}={best[key]}' for key in ('power','trees','learning_rate','max_depth','num_leaves','min_child_samples','reg_lambda')) + '。'])
    lines.extend('- ' + item for item in active)
    log = (base / 'TPE_features19_20260929.log').read_text(encoding='utf-8', errors='replace')
    lines.append('- 日志：' + ('发现Traceback，需检查运行错误。' if 'Traceback (most recent call last)' in log else '未发现Python异常堆栈。'))
    lines.extend(['- 仅汇总已完整评价24个起点的候选；局部进度不作为最终分数。', ''])
    if not output.exists():
        output.write_text('# TGB实验进度：每7分钟记录\n\n', encoding='utf-8')
    with output.open('a', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')
    state_file.write_text(json.dumps(dict(timestamp=now.timestamp(), complete=complete), ensure_ascii=False), encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
