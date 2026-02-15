# Deploy to GitHub & Streamlit Cloud

## 1. Push to GitHub

### Option A: Create repo on GitHub website, then push

1. **Create a new repository on GitHub**
   - Go to https://github.com/new
   - Repository name: e.g. `ML-Assignment-2` or `wine-quality-classifier`
   - Choose **Public**
   - Do **not** add README, .gitignore, or license (we already have them)
   - Click **Create repository**

2. **Push your local project** (run in terminal from project folder):

   ```bash
   cd /home/erl-rohit/Videos/ML-assignment-2

   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

   Replace `YOUR_USERNAME` with your GitHub username and `YOUR_REPO_NAME` with the repo name you chose.

3. **If GitHub asks for login:** use your GitHub username and a **Personal Access Token** (not your password). Create one at: https://github.com/settings/tokens (scope: `repo`).

### Option B: Using GitHub CLI (if installed)

```bash
cd /home/erl-rohit/Videos/ML-assignment-2
gh auth login
gh repo create ML-Assignment-2 --public --source=. --push
```

---

## 2. Deploy on Streamlit Community Cloud

1. Go to **https://streamlit.io/cloud**
2. **Sign in** with your GitHub account
3. Click **"New app"**
4. **Repository:** select your repo (e.g. `YOUR_USERNAME/ML-Assignment-2`)
5. **Branch:** `main`
6. **Main file path:** `app.py`
7. Click **Deploy**

Your app will be live at a URL like: `https://YOUR_APP_NAME.streamlit.app`

---

## 3. (Optional) Set your Git identity

If you want your commits to show your name/email:

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

Then amend the last commit to use it:

```bash
git commit --amend --reset-author --no-edit
git push -u origin main
```

(If you already pushed, use `git push --force-with-origin main` after amending.)
