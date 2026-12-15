# Customer Segmentation Using Python and Machine Learning

## 1. Project Overview

Customer segmentation is the process of dividing customers into distinct groups based on shared characteristics, purchasing behaviour, demographics and spending patterns.

This project uses the **Marketing Campaign Dataset** obtained from Kaggle to analyse customer demographics, spending habits and purchasing behaviour, with the objective of identifying meaningful customer segments.

The project applies Python-based data analysis techniques, including data cleaning, feature engineering and Exploratory Data Analysis (EDA), with a planned application of unsupervised machine learning techniques such as Principal Component Analysis (PCA) and K-Means clustering.

The insights generated can help businesses better understand their customers, develop targeted marketing strategies, improve customer engagement and make data-driven business decisions.

## 2. Project Objectives

The main objectives of this project are to:

- Explore customer demographics and purchasing behaviour.
- Identify patterns in customer spending across different product categories.
- Analyse customer preferences across shopping channels.
- Clean and prepare the dataset for analysis and machine learning.
- Create meaningful features that provide additional insights into customer behaviour.
- Apply dimensionality reduction techniques using PCA.
- Use clustering algorithms to group customers with similar characteristics.
- Interpret customer segments and develop actionable business recommendations.

## 3. Dataset Description

The project uses the Marketing Campaign Dataset, which contains customer information and purchasing behaviour collected for marketing analysis.

The original dataset contains **2,240 customer records and 29 columns**.

The dataset includes information in the following categories:

### A. Customer Demographics

| Column | Description |
|---|---|
| Year_Birth | Customer's year of birth |
| Education | Customer's education level |
| Marital_Status | Customer's marital status |
| Income | Customer's yearly household income |
| Kidhome | Number of children in the household |
| Teenhome | Number of teenagers in the household |

### B. Product Spending

These columns represent the amount spent by customers on different product categories.

| Column | Description |
|---|---|
| MntWines | Spending on wine products |
| MntFruits | Spending on fruits |
| MntMeatProducts | Spending on meat products |
| MntFishProducts | Spending on fish products |
| MntSweetProducts | Spending on sweet products |
| MntGoldProds | Spending on gold products |

### C. Purchasing Behaviour

| Column | Description |
|---|---|
| NumDealsPurchases | Purchases made using discounts |
| NumWebPurchases | Purchases made through the website |
| NumCatalogPurchases | Purchases made through catalogues |
| NumStorePurchases | Purchases made in physical stores |
| NumWebVisitsMonth | Website visits per month |

### D. Marketing Campaign Response

The dataset also contains information about customer responses to previous marketing campaigns, including campaign acceptance indicators and responses to the most recent campaign.

### E. Customer Registration

| Column | Description |
|---|---|
| Dt_Customer | Date when the customer enrolled |
| Recency | Number of days since the customer's last purchase |
| Complain | Whether the customer complained in the last two years |

## 4. Technologies and Libraries Used

The project uses Python and its data analytics ecosystem.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Data preprocessing and machine learning |
| Jupyter Notebook | Interactive development and analysis |

## 5. Project Methodology

The project follows a structured data analytics workflow.

### Step 1: Data Loading and Inspection

The dataset was imported into Python using Pandas.

Initial inspection involved:

- Examining the dataset dimensions using `shape`.
- Checking column names using `columns`.
- Reviewing the first few records using `head()`.
- Examining data types using `info()`.
- Generating descriptive statistics using `describe()`.

This helped establish an understanding of the dataset's structure, identify potential data quality issues and determine the appropriate preprocessing steps.

### Step 2: Data Cleaning

Data cleaning was performed to improve the quality and reliability of the dataset.

The following activities were carried out:

**Handling missing values**

The Income column contained 24 missing values. These records were removed to ensure that missing income information did not affect subsequent analysis.

**Checking duplicate records**

Duplicate records were checked to establish whether the dataset contained repeated customer entries.

No duplicate records were identified.

**Handling unusual observations**

Customer ages and income values were examined to identify unusual observations that could distort the analysis.

The age and income distributions were investigated, and extreme observations were excluded using the selected cleaning criteria.

After the cleaning process, the working dataset contained approximately **2,212 customer records**.

### Step 3: Feature Engineering

Feature engineering involved creating new variables from existing columns to provide more meaningful information for customer analysis.

The following features were created:

| Feature | Description |
|---|---|
| Age | Customer's age calculated from Year_Birth |
| Spent | Total customer spending across the six product categories |
| Children | Combined number of children and teenagers in the household |
| Is_Parent | Indicates whether a customer has children |
| Living_With | Simplified customer living or relationship category |
| Family_Size | Estimated household family size |
| Customer_For | Number of days since customer registration, based on the analysis reference date |

These features help simplify customer information and provide additional variables for identifying behavioural patterns.

### Step 4: Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the characteristics and relationships within the dataset.

The analysis focused on several areas.

**A. Demographic Analysis**

Customer age, education, marital status and family characteristics were examined to understand the demographic composition of the customer base.

**B. Spending Analysis**

Total spending was calculated using the six product spending columns.

This allowed comparison of customer expenditure across different product categories.

**C. Purchasing Behaviour**

Purchasing behaviour was examined across:

- Physical store purchases.
- Website purchases.
- Catalogue purchases.
- Website visits.

This helped identify customer preferences across different shopping channels.

**D. Family Characteristics**

The analysis examined household size, the presence of children and the relationship between family characteristics and customer spending.

**E. Customer Registration**

Customer registration duration was examined to understand how long customers had been associated with the business.

### Step 5: Data Standardisation (Planned)

Before applying clustering algorithms, numerical features will be standardised using Scikit-learn's `StandardScaler`.

Standardisation is important because different variables may have different measurement scales.

For example, customer income may have much larger numerical values than the number of purchases.

Without standardisation, variables with larger numerical ranges could disproportionately influence the clustering algorithm.

StandardScaler transforms numerical features to have approximately:

- Mean = 0
- Standard deviation = 1

### Step 6: Principal Component Analysis (PCA) (Planned)

Principal Component Analysis is a dimensionality reduction technique.

It will be used to reduce the number of dimensions in the prepared dataset while retaining as much of the original data's variation as possible.

PCA can:

- Reduce the complexity of the dataset.
- Help address correlated features.
- Improve the efficiency of subsequent analysis.
- Make high-dimensional data easier to visualise.

### Step 7: Customer Clustering (Planned)

K-Means clustering will be applied to group customers according to similarities in their characteristics and purchasing behaviour.

The process will involve:

1. Selecting relevant numerical features.
2. Determining a suitable number of clusters.
3. Applying the K-Means algorithm.
4. Assigning customers to their respective clusters.
5. Examining the characteristics of each cluster.

The Elbow Method will help identify a suitable number of clusters by examining the within-cluster sum of squares.

The Silhouette Score will also be considered to evaluate cluster cohesion and separation.

### Step 8: Customer Segment Interpretation (Planned)

After clustering, each customer segment will be examined to understand its characteristics.

Potential business interpretations could include:

- High-value customers.
- Customers with moderate spending.
- Low-spending customers.
- Customers with specific product preferences.
- Customers who respond positively to promotional offers.

These interpretations will depend on the actual results generated by the clustering model.

## 6. Preliminary Findings and Insights

The exploratory analysis conducted so far has revealed several interesting patterns.

### Customer Demographics

- The average customer age was approximately 52 years.
- Approximately 71.44% of customers were classified as parents.
- Approximately 64.53% were classified under the Partner living-status category.
- A family size of three was the most common estimated family size in the analysis.

### Customer Spending

- Wine products recorded the highest total spending.
- Meat products recorded the second-highest total spending.
- Average customer spending was approximately 607.
- Median customer spending was approximately 397.

The difference between the mean and median suggests a positively skewed spending distribution, indicating that some customers spend considerably more than others.

### Purchasing Behaviour

The average number of purchases across the different shopping channels was:

| Shopping Channel | Average Purchases |
|---|---:|
| Physical Stores | 5.80 |
| Website | 4.09 |
| Catalogue | 2.67 |

Physical stores recorded the highest average number of purchases among the three channels.

*Note: These are preliminary findings from the exploratory analysis. Exact final statistics should be verified against the final cleaned dataset.*

## 7. Business Value of the Project

Customer segmentation can provide businesses with useful information for making marketing and customer relationship decisions.

Potential applications include:

**Targeted Marketing**

Businesses can develop marketing campaigns based on the preferences and spending habits of different customer groups.

**Customer Retention**

Identifying valuable customers can help businesses develop strategies to maintain long-term customer relationships.

**Product Recommendations**

Understanding product preferences can help businesses recommend relevant products to different customer segments.

**Promotional Strategies**

Businesses can identify customers who respond positively to discounts and promotional campaigns.

**Improved Resource Allocation**

Marketing resources can be directed towards customer groups with greater potential value.

## 8. Project Structure

The repository is organised as follows:

```text
CUSTOMER-SEGMENTATION-PROJECT/
│
├── data/
│   └── marketing_campaign.csv
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
├── README.md
│
└── requirements.txt
```

*The structure above is a suggested organisation for the project repository.*

## 9. How to Run the Project

### Prerequisites

Ensure that Python is installed on your computer.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd CUSTOMER-SEGMENTATION-PROJECT
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook and execute the cells sequentially.

### Required Libraries

The project uses the following Python libraries:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

## 10. Current Project Status

The project is currently undergoing development.

| Project Stage | Status |
|---|---|
| Data loading and inspection | Completed |
| Missing value analysis | Completed |
| Duplicate checks | Completed |
| Data cleaning | Completed |
| Feature engineering | Completed |
| Initial exploratory data analysis | Completed |
| Spending and purchasing behaviour analysis | In progress |
| Data visualisation | In progress |
| Correlation analysis | Pending |
| Feature preparation | Pending |
| Data standardisation | Pending |
| PCA | Pending |
| K-Means clustering | Pending |
| Cluster evaluation | Pending |
| Business recommendations | Pending |

## 11. Conclusion

This project demonstrates how Python and data analytics techniques can be used to transform raw customer information into meaningful business insights.

Through data cleaning, feature engineering and exploratory data analysis, the project provides an understanding of customer demographics, spending patterns and purchasing behaviour.

The next stage involves applying unsupervised machine learning techniques to identify customer groups with similar characteristics.

Ultimately, the project aims to demonstrate how data-driven customer segmentation can support better marketing decisions, improve customer relationships and help businesses understand their customers more effectively.

---

**Author:** Winnie Ayitso Jomo

**Field:** Mathematics and Computer Science | Data Analytics | Machine Learning

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
