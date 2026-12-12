'''
Diagnoses the 404: calls the API in different ways to see which one works.
Does not print the secret. Run: python3 step1b_diagnose.py
'''
import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
USER_AGENT = "Mozilla/5.0 (Macintosh) cs441-course-project/1.0"
TEST_QUERY = "{ rateLimitData { limitPerHour pointsSpentThisHour } }"

# Read the client ID and secret from .env
env = {}
for line in open(os.path.join(HERE, ".env"), encoding="utf-8"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
CLIENT_ID = env["WCL_CLIENT_ID"]
CLIENT_SECRET = env["WCL_CLIENT_SECRET"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # don't follow redirects, so we can see where they point to


opener = urllib.request.build_opener(NoRedirect)


def get_token(host):
    ''' Requests a token from https://<host>/oauth/token '''
    auth = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    request = urllib.request.Request(
        f"https://{host}/oauth/token",
        data=b"grant_type=client_credentials",
        headers={
            "Authorization": f"Basic {auth}",
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded"
        }
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["access_token"]


def try_call(label, url, token, method="POST", use_user_agent=True):
    ''' Calls the API once and prints the status (and the redirect / page title on errors) '''
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    if use_user_agent:
        headers["User-Agent"] = USER_AGENT

    if method == "POST":
        headers["Content-Type"] = "application/json"
        body = json.dumps({"query": TEST_QUERY}).encode()
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    else:
        url = url + "?" + urllib.parse.urlencode({"query": TEST_QUERY})
        request = urllib.request.Request(url, headers=headers, method="GET")

    try:
        with opener.open(request, timeout=30) as response:
            body = response.read().decode(errors="replace")
            print(f"[{label}] {response.status}  {body[:200]}")
    except urllib.error.HTTPError as e:
        location = e.headers.get("Location")
        body = e.read().decode(errors="replace")
        title = body.split("<title>")[1].split("</title>")[0] if "<title>" in body else body[:200]
        redirect = f"  -> redirects to {location}" if location else ""
        print(f"[{label}] HTTP {e.code}{redirect}  | {title.strip()[:200]}")
    except Exception as e:
        print(f"[{label}] error: {e}")


for token_host in ["forever.warcraftlogs.com", "www.warcraftlogs.com"]:
    print(f"\n===== token from {token_host} =====")
    try:
        token = get_token(token_host)
        print("token OK")
    except Exception as e:
        print("token failed:", e)
        continue

    for api_host in ["forever.warcraftlogs.com", "www.warcraftlogs.com"]:
        base_url = f"https://{api_host}/api/v2/client"
        try_call(f"POST {api_host} with UA", base_url, token, "POST", True)
        try_call(f"POST {api_host} without UA", base_url, token, "POST", False)
        try_call(f"POST {api_host} trailing slash", base_url + "/", token, "POST", True)
        try_call(f"GET  {api_host}", base_url, token, "GET", True)
