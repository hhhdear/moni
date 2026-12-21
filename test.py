"""手动运行的接口探测，导入模块和发现单元测试时不调用平台。"""


def main():
    import os

    import requests

    url = "https://agi.tongji.edu.cn/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {os.getenv('TONGJI_API_KEY')}",
        "Content-Type": "application/json",
    }
    body = {"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "hello"}]}
    resp = requests.post(
        url, headers=headers, json=body, timeout=30, proxies={"http": None, "https": None}
    )
    print(resp.status_code)
    print(resp.json())


if __name__ == "__main__":
    main()
