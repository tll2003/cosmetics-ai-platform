"""Agent 基类 —— 提供通用的文本提取工具方法"""
import re
import logging

logger = logging.getLogger(__name__)


class BaseAgent:
    """所有 Agent 的基类"""

    @staticmethod
    def _extract_section(text: str, keywords: str) -> str:
        """从分析文本中提取特定章节的关键内容"""
        lines = text.split("\n")
        capture = False
        result = []
        for line in lines:
            if re.search(keywords, line, re.IGNORECASE):
                capture = True
                continue
            if capture:
                if re.match(r'^\s*(?:#{1,3}\s*|\d+\.\s*|[A-Z一-鿿]{2,}[:：]|[-*]{2,})', line):
                    break
                if line.strip():
                    result.append(line.strip())
        return "\n".join(result[:5]) if result else ""

    @staticmethod
    def _safe_extract_json(text: str) -> dict:
        """从LLM输出中安全提取JSON"""
        import json
        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # 尝试从 markdown code block 中提取
        match = re.search(r'```(?:json)?\s*\n(.*?)\n```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        # 返回空字典
        logger.warning("无法从LLM输出中提取JSON，返回空字典")
        return {}
