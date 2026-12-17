# Incident report: routing outage, 12 July 2024

On 12 July 2024 the Project Heron pilot stopped producing routes for six hours. The cause was an unannounced change to the Cartolabs map API, which returned road segments in a new format that Heron could not parse.

Drivers on the pilot corridor fell back to their standard routes until the fix was deployed.

The postmortem was written by Jonas Lindqvist. The main action was to add contract tests that check every vendor API response against the expected schema before it reaches production.
