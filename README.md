# Customer Segmentation Project

Segments customers by **behavior** (orders per year, order value, recency) and
**demographics** (age, income) using K-Means clustering, then analyses purchase
patterns and what each segment prefers to buy.

## What this project does
1. Loads customer data (`data/customers.csv`, 600 customers, sample data included)
2. Scales the features and picks the best number of clusters (elbow method + silhouette score)
3. Clusters customers with K-Means (scikit-learn)
4. Builds a profile for each segment (size, income, spend, recency, top category)
5. Visualizes the segments and saves charts, tables and a labeled customer file

## Results (4 segments, silhouette score 0.53)

| Segment | Customers | Avg income (k) | Orders/yr | Avg order | Days since last buy | Revenue share |
|---|---|---|---|---|---|---|
| VIP Loyalists | 119 (20%) | 95 | 30 | 137 | 14 | 65% |
| Budget Frequent Buyers | 181 (30%) | 34 | 26 | 27 | 23 | 17% |
| Premium Occasional Shoppers | 121 (20%) | 89 | 5 | 174 | 110 | 15% |
| At-Risk / Inactive | 179 (30%) | 55 | 4 | 36 | 190 | 4% |

### Charts
| | |
|---|---|
| ![k](images/1_choose_k.png) | ![map](images/2_segments_map.png) |
| ![income](images/3_income_vs_frequency.png) | ![size](images/4_size_vs_revenue.png) |
| ![profiles](images/5_segment_profiles.png) | ![category](images/6_category_preferences.png) |

## Key insights and recommended actions
- **VIP Loyalists** are 20% of customers but bring about 65% of revenue. Protect them with a loyalty program, early access to new products and premium support. They mainly buy Electronics.
- **Budget Frequent Buyers** order often but spend little per order and mostly buy Grocery. Use bundles, multi-buy offers and free-delivery thresholds to raise order value.
- **Premium Occasional Shoppers** have high income and big baskets but have not bought for about 110 days. Send personalized reminders and new-arrival emails in Electronics and Home to bring them back sooner.
- **At-Risk / Inactive** customers are 30% of the base but only 4% of revenue and have been away about 190 days. Run a low-cost win-back campaign (discount code, survey) and do not spend heavily on them.

## How to run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```
To use your own data, replace `data/customers.csv` and keep the column names:
`CustomerID, Age, Annual_Income_k, Purchase_Frequency, Avg_Order_Value, Recency_Days, Preferred_Category, Gender`.

## Output files
- `segment_summary.csv` – profile of each segment
- `customers_segmented.csv` – every customer with their segment
- `images/` – all charts

## Tech used
Python, pandas, NumPy, scikit-learn (K-Means, PCA, StandardScaler), Matplotlib

> Note: the dataset is synthetic sample data created for learning purposes.
