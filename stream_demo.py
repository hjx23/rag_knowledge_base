from openai import OpenAI
from model_config import MODEL_EP_ID,API_KEY

llm_client = OpenAI(api_key=API_KEY,base_url="https://ark.cn-beijing.volces.com/api/v3")
result = llm_client.chat.completions.create(model=MODEL_EP_ID,messages=[{"role":"user","content":"一百个字介绍一下红楼梦"}], stream=True)
for chunk in result:
    if chunk.choices:
        if chunk.choices[0].delta.content:
            text = chunk.choices[0].delta.content#这样就拿到了流式每次的增量
            print(text, end="", flush=True)#防止换行