  # UKE Premedication Review App - Docker Compose Deployment

  This is a standalone CPU-only deployment for the UKE premedication review dashboard.

  The GPU extraction pipeline is not expected to run inside this container. The container is for reviewing already-
  generated results.

  ## Included Runtime Data

  The compose setup expects these files/folders next to docker-compose.yml:

  - uke_database.db
  - uploads/
  - annotated/
  - outputs/
  - data/

  These are mounted into the container so doctor reviews and database changes persist after container restarts.

  ## Configuration

  Create `.env` next to `docker-compose.yml` before starting:

  ```bash
  cp .env.example .env
  chmod 600 .env
  # edit SESSION_SECRET, DEFAULT_ADMIN_USERNAME, DEFAULT_ADMIN_PASSWORD
  ```

  Compose passes `.env` to the container via `env_file`. Never commit `.env`.

  ## Start

  Run from this project folder:

  ```bash
  docker compose up -d --build

  If the server uses the older Compose command:

  docker-compose up -d --build

  ## Open App

  The app listens on port 8080:

  http://SERVER_ADDRESS:8080

  ## Check Status

  docker compose ps

  ## View Logs

  docker compose logs -f

  ## Stop

  docker compose down

  ## Restart

  docker compose restart

  ## Update After New GPU Processing

  Copy the updated runtime files into this same project folder:

  - uke_database.db
  - uploads/
  - annotated/
  - outputs/
  - data/

  Then restart:

  docker compose restart

  If Python code or Dockerfile changed, rebuild:

  docker compose up -d --build

  ## Notes

  This deployment uses requirements-core.txt, not requirements.txt.

  requirements.txt contains GPU/full-pipeline dependencies and should not be used for the CPU review server.

