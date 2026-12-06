# Machine-Learning-Final-Project

## Central Question 
Given a new power plant with certain specifications and generation expectations, can we predict the amount of various emissions of the new plant?


## Dashboard
The Dashboard can be found at this link.

https://maxwellcooper1.github.io/Machine-Learning-Final-Project/

The published dashboard estimates annual CO<sub>2</sub>, SO<sub>2</sub>, and NO<sub>x</sub> for a fuel, prime mover and generation level. Its other views explore the cleaned data and compare regression models. The local Python app and GitHub Pages serve the same files from `dashboard/static_site/`.

See [`dashboard/README.md`](dashboard/README.md) for how to run, rebuild and publish them.

## Additional Links:
- https://www.eia.gov/electricity/data/emissions/
- https://www.eia.gov/electricity/annual/ 

## Reproducing the notebooks

Use Python 3.12 from the repository root. Install the dashboard requirements and the Excel reader and plotting packages used by the notebooks:

```bash
python -m pip install -r dashboard/requirements.txt
python -m pip install openpyxl seaborn
```

The model review used pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Record the versions used for a new export. Some OLS predictions change with the numerical environment, especially in the interaction space.

The split in the submitted models is by record. A plant can appear in both training and test data. Evaluation specifically on unseen plants requires holding out entire plant codes.

## AI Notice

For Cooper Bebeau

Use of ChatGPT-6.2 Astra for general debugging and help with creating some features in the dashboard code. I was not the main contributor to the other code files relating to the model that I modified, but I fixed small bugs or issues that I found mostly from my own knowledge and one simple general debug prompt given the entire repository.

For Maxwell Cooper

This is still Cooper Bebeau writing this, but I believe that Max made the part of the original dashboard and GitHub Pages code with Claude. I do not believe he used it for anything else. 
