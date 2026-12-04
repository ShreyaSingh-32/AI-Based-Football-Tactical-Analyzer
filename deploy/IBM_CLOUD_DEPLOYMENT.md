# IBM Cloud Deployment & GitHub Workflow Guide

## Step 1: Refine & Debug in IBM Bob IDE
1. Open the `football-tactical-analyzer` folder in **IBM Bob IDE**.
2. Create a Python virtual environment and install packages:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run `pytest` in the IBM Bob terminal to validate the analytical engine and AI brief generator.
4. Use IBM Bob inline diagnostics to inspect edge cases (empty CSV/JSON uploads or custom formations).

## Step 2: Push to GitHub Repository
```bash
git init
git add .
git commit -m "Initial commit: AI-Based Football Tactical Performance Analyzer"
git branch -M main
git remote add origin https://github.com/<your-username>/football-tactical-analyzer.git
git push -u origin main
```

## Step 3: Deploy on IBM Cloud Code Engine
1. Log in to **IBM Cloud** (`ibmcloud login`) and target your resource group & region:
   ```bash
   ibmcloud target -g Default -r us-south
   ```
2. Create or select a Code Engine project:
   ```bash
   ibmcloud ce project create --name football-tactical-proj
   ibmcloud ce project select --name football-tactical-proj
   ```
3. Build and deploy directly from your GitHub repo using `deploy/Dockerfile`:
   ```bash
   ibmcloud ce app create \
     --name football-tactical-analyzer \
     --build-source https://github.com/<your-username>/football-tactical-analyzer \
     --build-context-dir . \
     --dockerfile deploy/Dockerfile \
     --port 8080 \
     --min-scale 1
   ```
4. Open the generated IBM Cloud public URL to access the live dashboard.
