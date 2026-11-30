# Deployment guide

## Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub.
2. Select the public repository `pgminhkhanh2002-stack/quantlab.minh`.
3. Select branch `main` and entry file `app.py`.
4. Choose an available application subdomain and deploy.
5. Open the resulting public URL and verify all seven research sections.
6. In Yahoo Finance mode, verify that historical prices load with provider access.
7. Review platform logs if data downloading fails.

## Render

The repository also includes a `render.yaml` Blueprint for a Python web service.
The platform may charge for hosting depending on current plan availability.
Review the plan before confirming provisioning.

1. Sign in at https://dashboard.render.com.
2. Create a Blueprint from the GitHub repository.
3. Inspect the `render.yaml` service configuration and select the allowed plan.
4. Deploy, then verify `/_stcore/health` and load the full dashboard.

## Go live checklist

- CI passes on the deployed commit.
- Homepage loads on a new browser.
- Every research tab renders and no stack trace is visible.
- Synthetic data workflow runs without an external API.
- Changing model assumptions updates option values.
- CSV exports download successfully.
- Yahoo Finance mode returns historical observations or shows a clear error.
- Public URL is stable and only then added to LinkedIn and a CV.

A passing GitHub Actions test is not proof of successful cloud deployment.
