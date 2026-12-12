'''
Shared Warcraft Logs API helpers: read .env, get an OAuth token, send GraphQL requests.
'''
import base64
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN_URL = "https://www.warcraftlogs.com/oauth/token"      # the token must come from www
API_URL = "https://forever.warcraftlogs.com/api/v2/client"  # the data comes from the forever site
USER_AGENT = "cs441-course-project/1.0"
_cached_token = None


def load_env():
    '''
    Reads key=value pairs from the .env file next to this script
    Output: a dict, e.g. {"WCL_CLIENT_ID": ..., "WCL_CLIENT_SECRET": ...}
    '''
    env = {}
    with open(os.path.join(HERE, ".env"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    return env


def get_token():
    ''' Returns an access token (requested once, then cached) '''
    global _cached_token
    if _cached_token:
        return _cached_token

    env = load_env()
    auth = base64.b64encode(f"{env['WCL_CLIENT_ID']}:{env['WCL_CLIENT_SECRET']}".encode()).decode()
    request = urllib.request.Request(
        TOKEN_URL,
        data=b"grant_type=client_credentials",
        headers={
            "Authorization": f"Basic {auth}",
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded"
        }
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        _cached_token = json.load(response)["access_token"]
    return _cached_token


def gql(query, variables=None, retries=8):
    '''
    Sends one GraphQL request
    Input: query string, variables dict, number of retries
    Output: (data, errors)
    '''
    body = json.dumps({"query": query, "variables": variables or {}}).encode()

    for attempt in range(retries):
        request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {get_token()}",
                "User-Agent": USER_AGENT,
                "Content-Type": "application/json",
                "Accept": "application/json"
            }
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.load(response)
                return result.get("data"), result.get("errors")

        except urllib.error.HTTPError as e:
            message = e.read().decode(errors="replace")[:300]
            if e.code == 429 and attempt < retries - 1:
                # Over the hourly limit: wait for the points to reset, then retry
                print("  Rate limit hit (HTTP 429), waiting 10 minutes before retrying ...", flush=True)
                time.sleep(600)
                continue
            return None, [{"message": f"HTTP {e.code}: {message}"}]

        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5)
                continue
            return None, [{"message": str(e)}]

    return None, [{"message": "retries exhausted"}]


def rate_limit():
    ''' Returns the current rate limit info (limitPerHour, pointsSpentThisHour, pointsResetIn) '''
    data, _ = gql("{ rateLimitData { limitPerHour pointsSpentThisHour pointsResetIn } }")
    return (data or {}).get("rateLimitData")


def wait_if_needed(margin=60):
    '''
    If this hour's points are almost used up, sleep until they reset
    Input: margin is how many points we want to keep in reserve
    Output: the rate limit info
    '''
    limit_info = rate_limit() or {}
    spent = limit_info.get("pointsSpentThisHour", 0)
    limit = limit_info.get("limitPerHour", 1000)

    if spent > limit - margin:
        wait = int(limit_info.get("pointsResetIn", 3600)) + 15
        print(f"  Points used this hour = {spent:.0f}/{limit}, waiting {wait // 60} minutes ...")
        time.sleep(wait)

    return limit_info
