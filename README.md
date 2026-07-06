# Football PCA recruitment analyzer

This repository now contains a Python rewrite of the sample R project for football player replacement analysis.

The main logic lives in `pca_backend.py` and the Streamlit UI is in `streamlit_app.py`. The app uses the sample dataset in `sample data/cleaned_full_data.csv` to:

1. Filter a reference player pool by role, squad, age, and matches played.
2. Run PCA on a selected stat profile.
3. Cluster players in PCA space.
4. Rank the most similar replacement candidates.

### How to run it

1. Install the requirements.

   ```
   pip install -r requirements.txt
   ```

2. Start the app.

   ```
   streamlit run streamlit_app.py
   ```
