'''
Step 1: test whether we can connect to the Warcraft Logs API for WoW Forever.
Only uses the Python standard library, nothing to install.
Run (in Terminal):
    cd ~/Desktop/Coursework/UIUC/cs441/wow_project
    python3 step1_test_connection.py
'''
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

HOST = "https://forever.warcraftlogs.com"
# Note: the token must come from the www site; a token from the forever site gets 404 on the API (tested 12/10)
TOKEN_URL = "https://www.warcraftlogs.com/oauth/token"
API_URL = HOST + "/api/v2/client"


def load_env(path=".env"):
    ''' Reads key=value pairs from the .env file next to this script '''
    here = os.path.dirname(os.path.abspath(__file__))
    env = {}
    with open(os.path.join(here, path), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env


def get_token(client_id, client_secret):
    ''' Requests an access token with the client credentials '''
    auth = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    data = urllib.parse.urlencode({"grant_type": "client_credentials"}).encode()
    request = urllib.request.Request(
        TOKEN_URL,
        data=data,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded"
        }
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["access_token"]


def gql(token, query):
    ''' Sends one GraphQL query and returns the JSON response '''
    request = urllib.request.Request(
        API_URL,
        data=json.dumps({"query": query}).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    env = load_env()
    client_id = env.get("WCL_CLIENT_ID")
    client_secret = env.get("WCL_CLIENT_SECRET")
    if not client_id or not client_secret:
        sys.exit("WCL_CLIENT_ID or WCL_CLIENT_SECRET in .env is empty, please fill them in first.")

    print("1) Requesting a token ...")
    try:
        token = get_token(client_id, client_secret)
    except urllib.error.HTTPError as e:
        sys.exit(f"Failed to get a token (HTTP {e.code}): {e.read().decode()[:300]}\n"
                 "   Usually the client ID / secret is wrong.")
    print("   Got the token")

    print("2) Querying the rate limit and the Forever zone list ...")
    query = """
      {
        rateLimitData { limitPerHour pointsSpentThisHour pointsResetIn }
        worldData { zones { id name encounters { id name } } }
      }"""
    try:
        result = gql(token, query)
    except urllib.error.HTTPError as e:
        body = e.read().decode()[:500]
        hint = ""
        if "Use New Limits" in body or "profile" in body:
            hint = ("\n   Go to your forever.warcraftlogs.com profile -> Web API, "
                    "click \"Use New Limits\", then run this again.")
        sys.exit(f"API request failed (HTTP {e.code}): {body}{hint}")

    if "errors" in result:
        print("The API returned errors:", json.dumps(result["errors"], ensure_ascii=False)[:800])
    data = result.get("data") or {}
    limit_info = data.get("rateLimitData") or {}
    print(f"   Connected. Points per hour = {limit_info.get('limitPerHour')}, "
          f"used this hour = {limit_info.get('pointsSpentThisHour')}")

    zones = (data.get("worldData") or {}).get("zones") or []
    print(f"\n{len(zones)} zones:")
    for zone in zones:
        encounters = zone.get("encounters") or []
        names = ", ".join(enc["name"] for enc in encounters[:8])
        more = " ..." if len(encounters) > 8 else ""
        print(f"  [{zone['id']}] {zone['name']}  ({len(encounters)} bosses): {names}{more}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step1_zones.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nFull result saved to {out_path}")


if __name__ == "__main__":
    main()
