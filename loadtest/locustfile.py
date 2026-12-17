import os, random
from locust import HttpUser, task, between

QUERIES = [l.strip() for l in open("loadtest/queries.txt", encoding="utf-8") if l.strip()]
MARK = os.environ.get("MARK_FALLBACK", "1") == "1"

class SearchUser(HttpUser):
    wait_time = between(0.5, 2)

    @task
    def search(self):
        with self.client.get("/search", params={"q": random.choice(QUERIES)},
                             name="/search", catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
                return
            used = r.json().get("answered_by", "?")
            if used != "bge" and MARK:
                r.failure("fallback:" + used)