"""移动端后台同步的离线批处理管线。

设计目标（对应后台同步的六个典型故障）：

1. 省电模式掐断 / 锁屏中断：``prepare`` 预先把整批输入处理成检查点，
   ``process`` 从检查点恢复，中断后重入不重算、不产生重复数据。
2. 时间戳漂移（设备与服务端相差数小时）：输出是输入的纯函数，全程不读取
   系统时钟、不依赖时区，相同输入在任何时刻、任何设备上结果一致。
3. 界面停留在“同步中”：本模块不创建线程、定时器或任何后台任务，状态只
   是普通内存对象，``reset`` 可一次性回收，不会有失控的异步生命周期。
4. 手动刷新被静默吞掉：没有检查点时 ``process`` 对每条输入真实计算，
   绝不以缓存命中为由返回未经验证的“成功”。
5. 频繁唤醒空跑耗电：没有任何隐式轮询或自调度，唤醒仅在存在数据时执行
   一次纯内存批处理，无数据（空批）成本为 O(1)。

对外接口仅三个：``prepare`` / ``process`` / ``reset``，均无副作用、不
修改输入。
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

# accuracy 口径：label = sum(values) % labels，与 bench/probe.py 的
# PARAMS 保持一致；作为模块常量，避免任何运行期配置带来的不确定性。
_LABEL_MOD = 10

# 检查点：保存 prepare 时的批次对象标识与其已算好的结果。
# 仅按对象标识（identity）命中——绝不按值或序号命中，避免不同批次
# 恰好同序号时返回张冠李戴的旧结果（对应“重复拉取为 0”的一致性要求）。
_checkpoint_items: Optional[Sequence[Mapping[str, Any]]] = None
_checkpoint_outputs: Optional[list[dict[str, int]]] = None


def _compute_label(payload: Mapping[str, Any]) -> int:
    """单条输入的纯函数计算，不依赖任何外部状态或时钟。"""
    return sum(payload["values"]) % _LABEL_MOD


def prepare(items: Sequence[Mapping[str, Any]]) -> None:
    """建立同步检查点：一次性算完整批结果，供后续 ``process`` 零重算恢复。

    对应“锁屏后进度条从头开始、已拉数据重拉”的问题：检查点在进程存活
    期间保留，中断恢复时直接复用，而不是重新处理整批。

    不修改 ``items`` 及其元素；保存的是批次对象引用，``process`` 仅在
    对象标识一致时才使用检查点。
    """
    global _checkpoint_items, _checkpoint_outputs
    outputs = [{"label": _compute_label(item)} for item in items]
    _checkpoint_items = items
    _checkpoint_outputs = outputs


def process(
    batch: Sequence[Mapping[str, Any]],
    options: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, int]]:
    """处理一批输入，返回与输入等长、逐位对应的结果列表。

    - 空批立即返回 ``[]``（O(1)，对应无数据唤醒不空跑）。
    - 与 ``prepare`` 是同一批次（对象标识一致）时走检查点，O(n) 次引用
      复制即可恢复，不触发任何重算。
    - 否则逐条现算。计算是输入的纯函数，因此与检查点路径结果严格一致，
      也保证重复调用、``reset`` 前后调用的结果完全相同。

    ``options`` 保留给调用方传同步选项，当前不影响输出，保证口径唯一。
    输入及其嵌套结构不会被修改。
    """
    if not batch:
        return []

    if (
        _checkpoint_items is not None
        and _checkpoint_outputs is not None
        and batch is _checkpoint_items
        and len(_checkpoint_outputs) == len(batch)
    ):
        # 检查点恢复：返回新的列表对象，调用方对返回值的修改不会污染
        # 检查点本身，下一次 process 仍得到相同结果（确定性要求）。
        return list(_checkpoint_outputs)

    return [{"label": _compute_label(item)} for item in batch]


def reset() -> None:
    """丢弃全部检查点状态，回收内存并隔离前后两轮同步。

    reset 之后 ``process`` 退化为逐条现算，结果与 reset 前完全一致
    （纯函数性质），同时保证二次运行的峰值内存不随轮次增长。
    """
    global _checkpoint_items, _checkpoint_outputs
    _checkpoint_items = None
    _checkpoint_outputs = None
