"""制度合规与安全作业RAG系统演示 规则配置，读取 compliance-safety-rag-demo/config/rules.toml。"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from qa_core.config import PROJECT_ROOT

DEFAULT_RULE_CONFIG_PATH = PROJECT_ROOT / "config" / "rules.toml"


@dataclass(frozen=True)
class QueryVariantReplacementRule:
    """一条确定性查询变体替换规则。"""

    when_any: tuple[str, ...]
    when_all: tuple[str, ...]
    replacements: tuple[tuple[str, str], ...]
    ignore_case: bool = False

    def matches(self, query: str) -> bool:
        source = query.lower() if self.ignore_case else query
        any_terms = tuple(item.lower() for item in self.when_any) if self.ignore_case else self.when_any
        all_terms = tuple(item.lower() for item in self.when_all) if self.ignore_case else self.when_all
        if any_terms and not any(term in source for term in any_terms):
            return False
        if all_terms and not all(term in source for term in all_terms):
            return False
        return bool(any_terms or all_terms)


@dataclass(frozen=True)
class QueryVariantRules:
    """查询变体规则集合。"""

    short_structured_max_chars: int
    short_structured_markers: tuple[str, ...]
    replacements: tuple[QueryVariantReplacementRule, ...]

    def is_short_structured_question(self, query: str) -> bool:
        compact = query.strip()
        if not compact or len(compact) > self.short_structured_max_chars:
            return False
        return any(marker in compact for marker in self.short_structured_markers)


@dataclass(frozen=True)
class RuleConfig:
    """制度合规与安全作业RAG系统演示 规则配置。"""

    query_variants: QueryVariantRules


@lru_cache(maxsize=1)
def get_rule_config(path: str | Path | None = None) -> RuleConfig:
    """读取 rules.toml。"""
    config_path = Path(path) if path else DEFAULT_RULE_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return RuleConfig(query_variants=_load_query_variant_rules(payload, config_path))


def _load_query_variant_rules(payload: dict, config_path: Path) -> QueryVariantRules:
    variant_payload = dict(payload.get("query_variants") or {})
    max_chars = int(variant_payload.get("short_structured_max_chars") or 0)
    markers = _clean_tuple(variant_payload.get("short_structured_markers", ()))
    replacements = tuple(
        _parse_replacement_rule(item, config_path)
        for item in variant_payload.get("replacements", ())
    )
    if max_chars <= 0:
        raise ValueError(f"query_variants.short_structured_max_chars 必须大于 0：{config_path}")
    if not markers:
        raise ValueError(f"query_variants.short_structured_markers 不能为空：{config_path}")
    if not replacements:
        raise ValueError(f"query_variants.replacements 不能为空：{config_path}")
    return QueryVariantRules(
        short_structured_max_chars=max_chars,
        short_structured_markers=markers,
        replacements=replacements,
    )


def _parse_replacement_rule(payload: dict, config_path: Path) -> QueryVariantReplacementRule:
    rule_payload = dict(payload or {})
    when_any = _clean_tuple(rule_payload.get("when_any", ()))
    when_all = _clean_tuple(rule_payload.get("when_all", ()))
    replacements = tuple(
        (str(pair[0]).strip(), str(pair[1]).strip())
        for pair in rule_payload.get("replace", ())
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and str(pair[0]).strip() and str(pair[1]).strip()
    )
    if not when_any and not when_all:
        raise ValueError(f"query_variants.replacements 中每条规则必须配置 when_any 或 when_all：{config_path}")
    if not replacements:
        raise ValueError(f"query_variants.replacements 中每条规则必须配置 replace：{config_path}")
    return QueryVariantReplacementRule(
        when_any=when_any,
        when_all=when_all,
        replacements=replacements,
        ignore_case=bool(rule_payload.get("ignore_case", False)),
    )


def _clean_tuple(items: object) -> tuple[str, ...]:
    """将 TOML 解析后的原始值转换为去空白的字符串元组。

    处理 TOML 数组解析时可能出现的边界情况：
      - None / 空数组 → 返回空元组
      - 含空白字符串 → 自动过滤
      - 含前后空格 → 自动 trim

    用于统一清洗 when_any、when_all、short_structured_markers 等
    规则配置中的字符串数组字段。
    """
    return tuple(str(item).strip() for item in items or () if str(item).strip())

