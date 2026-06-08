from typing import Any, Dict, List, Optional
import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class AMDClaude(BaseChatModel):
    model: str = "claude-haiku-4.5"
    api_key: str
    base_url: str = "https://llm-api.amd.com"
    max_tokens: int = 1024
    temperature: float = 1.0
    bound_tools: List[Dict[str, Any]] = []

    @property
    def _llm_type(self) -> str:
        return "amd-claude"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        formatted = []
        for t in tools:
            schema = (
                t.args_schema.model_json_schema()
                if hasattr(t, "args_schema") and t.args_schema
                else {"type": "object", "properties": {}}
            )
            schema.pop("title", None)
            formatted.append({
                "name": t.name,
                "description": t.description or "",
                "input_schema": schema,
            })
        return self.model_copy(update={"bound_tools": formatted})

    def _to_gateway_messages(self, messages: List[BaseMessage]):
        out = []
        system_text = None
        for m in messages:
            if m.type == "system":
                # Anthropic expects system prompt at the top level, not in messages
                system_text = m.content
            elif m.type == "tool":
                # Tool results must be user-role messages with tool_result content blocks
                out.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": m.content if isinstance(m.content, str) else str(m.content),
                    }],
                })
            elif m.type == "ai" and getattr(m, "tool_calls", None):
                # Reconstruct Anthropic-shaped assistant message with tool_use blocks
                content = []
                if m.content:
                    content.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    content.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc["args"],
                    })
                out.append({"role": "assistant", "content": content})
            else:
                role = {"human": "user", "ai": "assistant"}[m.type]
                out.append({"role": role, "content": m.content})
        return system_text, out

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text, gateway_messages = self._to_gateway_messages(messages)
        body: Dict[str, Any] = {
            "messages": gateway_messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
        }
        if system_text:
            body["system"] = system_text
        if self.bound_tools:
            body["tools"] = self.bound_tools

        r = requests.post(
            f"{self.base_url}/claude3/{self.model}/chat/completions",
            json=body,
            headers={"Ocp-Apim-Subscription-Key": self.api_key},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()

        content_blocks = data.get("content", [])
        text = "".join(
            block["text"] for block in content_blocks if block.get("type") == "text"
        )
        tool_calls = [
            {
                "name": block["name"],
                "args": block.get("input", {}),
                "id": block.get("id", ""),
                "type": "tool_call",
            }
            for block in content_blocks
            if block.get("type") == "tool_use"
        ]

        usage = data.get("usage", {})
        msg = AIMessage(
            content=text,
            tool_calls=tool_calls,
            usage_metadata={
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])
