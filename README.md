# Steam Data Analysis Project

Small project which takes steam review data, and tries to answer
measure the accuracy of the Steam bundling system (e.g., Steam bundles
games, but how similar are these games, how likely is it that
someone who likes one game will like another game within the bundle).
To do this, we have to use a proxy of purchases, plays, and 
recommendations. We then use cosine similarity collaborate filtering
to measure the similarity between each game within a bundle, and 
rate bundles off of their average connectedness.

This project uses Dask and NumPy. There is one file "full_file.py" which
has the source code for the project, and "cloud_compute.py" contains this
file, but adds a layer which allows you to connect to a Google Cloud client.

Results of this project are unknown, as the processing time of the full dataset
is much too large to complete in a reasonable amount of time (even with many cores
on Google Cloud). This may have something to do with the implementation being poor 
and not fully utilising Dask's parallelism; but there is definitely a limiting 
factor in the nature of the project, as we are trying to find the similarity of
N items to N items within M bundles for hundreds of thousands of users (e.g., finding 
the average similarity of items within a small bundle will already be computationally 
expensive). 