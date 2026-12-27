from langchain_upstage import ChatUpstage, UpstageEmbeddings


def invoke_solar(
    messages, *, model, temperature, max_tokens, tools=None,
    tool_choice="auto", return_message=False, timeout=None,
):
    """기본은 응답 텍스트, 도구 호출 처리 시에는 원래 메시지를 반환합니다."""
    chat_model = ChatUpstage(
        base_url="https://api.upstage.ai/v1",
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=0,
        **({"timeout": timeout} if timeout is not None else {}),
    )
    if tools:
        chat_model = chat_model.bind_tools(tools, tool_choice=tool_choice)
    response = chat_model.invoke(messages)
    return response if return_message else response.text


# 기존 분석과 문서 질의응답이 같은 ChatUpstage 호출을 사용합니다.
chat = invoke_solar


def embedding_model():
    return UpstageEmbeddings(
        model="solar-embedding-2", base_url="https://api.upstage.ai/v1",
        timeout=15, max_retries=0,
    )
