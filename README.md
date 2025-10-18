
# Smart Document Chat — Day 6 (Observability)

Adds Prometheus + Grafana with metrics for both services. Compose file spins up the stack.

Run:
  docker compose -f docker-compose.observability.yml up --build
Apps:
  Gateway    http://localhost:8080
  Prometheus http://localhost:9090
  Grafana    http://localhost:3000  (admin/admin first login)

Try:
  curl -s -X POST http://localhost:8080/upload -F "namespace=docs" -F "provider=local" -F "file=@/path/to/your.pdf"
  curl -s http://localhost:8080/ask -H "Content-Type: application/json" -d '{"question":"Who is the author?","namespace":"docs","provider":"local","top_k":4}'

Open the dashboard "Smart Doc Chat — Day 6 (FastAPI Metrics)" in Grafana.
