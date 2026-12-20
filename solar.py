from langchain_upstage import ChatUpstage, UpstageEmbeddings


def invoke_solar(messages, *, model, temperature, max_tokens):
    """ChatUpstage로 Solar에 메시지를 보내고 응답 텍스트를 돌려줍니다."""
    chat_model = ChatUpstage(
        base_url="https://api.upstage.ai/v1",
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=0,
    )
    return chat_model.invoke(messages).text


# 기존 분석과 문서 질의응답이 같은 ChatUpstage 호출을 사용합니다.
chat = invoke_solar


def embedding_model():
    return UpstageEmbeddings(
        model="solar-embedding-2", base_url="https://api.upstage.ai/v1",
        timeout=15, max_retries=0,
    )
