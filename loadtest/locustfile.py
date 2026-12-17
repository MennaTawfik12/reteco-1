import random
from locust import HttpUser, task, between

QUERIES = [l.strip() for l in open("loadtest/queries.txt", encoding="utf-8") if l.strip()]

class SearchUser(HttpUser):
    wait_time = between(0.5, 2)

    @task
    def search(self):
        self.client.get("/search", params={"q": random.choice(QUERIES)}, name="/search")