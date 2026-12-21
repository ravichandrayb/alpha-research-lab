# Adding the lab to options-dashboard

Nothing in the existing dashboard has to be replaced. The lab's API keeps running on port 5002, and its screens become one more tab.

1. Copy `frontend/src/alpha/` into the dashboard as `frontend/src/alpha/`. It uses only packages the dashboard already has.

2. In the dashboard's `frontend/vite.config.js`, add this line **above** the existing `/api` entry:

   ```js
   '/api/alpha': 'http://127.0.0.1:5002',
   ```

3. In the dashboard's `frontend/src/App.jsx`:

   ```jsx
   import AlphaResearchLab from './alpha/AlphaResearchLab'
   ```

   Add `'alpha-lab'` to the array of tab names, and next to the other tab panels:

   ```jsx
   {activeTab === 'alpha-lab' && <AlphaResearchLab />}
   ```

4. Start both backends: the dashboard as usual, and `python -m alpha_lab.cli serve` here.

To run one backend instead of two, install this package's requirements in the dashboard's environment, put `backend/` on `PYTHONPATH`, and register the routes: `app.register_blueprint(alpha_lab.api.blueprint())`.
