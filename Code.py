# Importing necessary libraries
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns 

#Loading the datasets
orders = pd.read_csv(r'C:\TFOD\Matplotlib and Seaborn\E-Commerce Sales & Customer Intelligence Analysis\Data\Raw Data\olist_orders_dataset.csv')
customers = pd.read_csv(r'C:\TFOD\Matplotlib and Seaborn\E-Commerce Sales & Customer Intelligence Analysis\Data\Raw Data\olist_customers_dataset.csv')
products = pd.read_csv(r'C:\TFOD\Matplotlib and Seaborn\E-Commerce Sales & Customer Intelligence Analysis\Data\Raw Data\olist_products_dataset.csv')
order_items = pd.read_csv(r'C:\TFOD\Matplotlib and Seaborn\E-Commerce Sales & Customer Intelligence Analysis\Data\Raw Data\olist_order_items_dataset.csv')
order_payments = pd.read_csv(r'C:\TFOD\Matplotlib and Seaborn\E-Commerce Sales & Customer Intelligence Analysis\Data\Raw Data\olist_order_payments_dataset.csv')

#Basic information and missing values about the datasets
Datasets = {
    "orders" : orders,
    "customers" : customers,
    "products" : products,
    "order_items" : order_items,
    "order_payments" : order_payments
}

for name,df in Datasets.items():
    print(f"\n{name.upper()}")
    print("Shape:",df.shape)
    print("Describe:",df.describe())
    print("Duplicates :",df.duplicated().sum())
    print("Missing values :\n",df.isnull().sum())

#Handling missing values and converting data types
#1.converting order_item dataset and orders dataset
order_items['shipping_limit_date'] = pd.to_datetime (order_items['shipping_limit_date'],errors='coerce')

orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'],errors='coerce')
orders['order_approved_at'] = pd.to_datetime(orders['order_approved_at'],errors='coerce')
orders['order_delivered_carrier_date'] = pd.to_datetime(orders['order_delivered_carrier_date'],errors='coerce')
orders['order_delivered_customer_date'] = pd.to_datetime(orders['order_delivered_customer_date'],errors='coerce')
orders['order_estimated_delivery_date'] = pd.to_datetime(orders['order_estimated_delivery_date'],errors='coerce')

#2. Handling missing values
products['product_category_name'] = products['product_category_name'].fillna('Unknown')

orders = orders[orders['order_status'] == 'delivered']

#Merging the datasets
#1.Merging order_items and orders dataset
Sales = pd.merge(order_items, orders, on='order_id', how = 'left')
#2.Merging the above dataset with customers dataset
Sales = pd.merge(Sales,customers,on = 'customer_id',how = 'left' )
#3.Merging the above dataset with products dataset
Sales = pd.merge(Sales,products,on='product_id',how = 'left')

print("Shape= ",Sales.shape)

Sales['price'] = pd.to_numeric(Sales['price'],errors = 'coerce')
Sales['freight_value'] = pd.to_numeric(Sales['freight_value'],errors='coerce')
Total_Revenue =Sales['price']+Sales['freight_value']
Sales['Total_Revenue'] = Total_Revenue

Sales['order_year'] = Sales['order_purchase_timestamp'].dt.year
Sales['order_month'] = Sales['order_purchase_timestamp'].dt.month
Sales['order_year_month'] = Sales['order_purchase_timestamp'].dt.to_period('M')

Sales = Sales.dropna(subset = ['order_purchase_timestamp'])
print(Sales.isnull().sum())

#To find outliers in the Total_Rvenue column
Q1 = Sales['Total_Revenue'].quantile(0.25)
Q3 = Sales['Total_Revenue'].quantile(0.75)

IQR = Q3 - Q1
print(IQR)

LOWER_BOUND = Q1 - 1.5*IQR
UPPER_BOUND = Q3 + 1.5*IQR

Outliers = (Sales['Total_Revenue']<LOWER_BOUND) | (Sales['Total_Revenue']>UPPER_BOUND)
outlier_rows = Sales[Outliers]
print("Number of Outliers:", outlier_rows.shape[0])

#Calculating KPI's
total_revenue = Sales['Total_Revenue'].sum()
Total_Orders = Sales['order_id'].nunique()
AverageOrderValue = (total_revenue)/(Total_Orders)
Delivery_Time = (Sales['order_delivered_customer_date'] - Sales['order_purchase_timestamp']).dt.days
avg_delivery_time = Delivery_Time.mean()

print('Total_Sales : ',total_revenue)
print('Total_Orders : ',Total_Orders)
print('AOV : ',AverageOrderValue)
print("Average Delivery Time:", avg_delivery_time)

#1.Monthly Revenue Trend 
Monthly_Revenue = Sales.groupby('order_year_month')['Total_Revenue'].sum().reset_index()
Monthly_Revenue['Total_Revenue'] = pd.to_numeric(Monthly_Revenue['Total_Revenue'],errors='coerce')
Monthly_Revenue['order_year_month'] = Monthly_Revenue['order_year_month'].astype(str)
sns.lineplot(x='order_year_month',y='Total_Revenue',data=Monthly_Revenue)
plt.xlabel('Month')
plt.ylabel('Total_Revenue')
plt.grid()
plt.xticks(rotation=45)
plt.show()
#Insights:
#The monthly revenue trends shows a general upward trend in revenue over time,with some seasonal fluctuations and a significant spike in revenue during the holidays and festive seasons.
#This indicates that the business is expanding and increasing its market presence over time.

#2.Top Product by Revenue
Top_Product = Sales.groupby('product_category_name')['Total_Revenue'].sum().reset_index()
Top_Product['Total_Revenue'] = pd.to_numeric(Top_Product['Total_Revenue'],errors='coerce')
Top_Product = Top_Product.sort_values(by='Total_Revenue',ascending=False)
sns.barplot(x='product_category_name',y='Total_Revenue',data=Top_Product.head(10))
plt.xticks(rotation=45)
plt.show()
#Insights:
#

#3.Top States by Revenue
Top_State = Sales.groupby('customer_state')['Total_Revenue'].sum().reset_index()
Top_State['Total_Revenue'] = pd.to_numeric(Top_State['Total_Revenue'],errors = 'coerce')
Top_State = Top_State.sort_values(by='Total_Revenue',ascending=False)
sns.barplot(x='customer_state',y='Total_Revenue',data=Top_State.head(10))
plt.xlabel('State')
plt.ylabel('Total Revenue')
plt.xticks(rotation = 45)
plt.show()

#4.Customer Behavior Analysis
customer_orders = Sales.groupby('customer_unique_id')['order_id'].nunique().reset_index()
customer_orders.rename(columns = {'order_id' : 'order_count'},inplace = True)

customer_orders['customer_type'] = np.where(customer_orders['order_count']>1,'repeat','one time')

customer_type_count = customer_orders['customer_type'].value_counts().reset_index()
customer_type_count.columns = ['customer_type', 'count']

sns.barplot(x='customer_type', y='count', data=customer_type_count)
plt.title('Repeat vs One-Time Customers')
plt.show()

#5.Revenue distribution 
sns.histplot(Sales['Total_Revenue'],bins=6,kde=True)
plt.title('Revenue distribution')
plt.xlabel('Total Revenue')
plt.show()

#6.Delivery time Distribution
sns.histplot(Delivery_Time,bins=6,kde=True)
plt.title('Delivery Time Distribution')
plt.xlabel('Delivery Time (days)')
plt.show()

#7.Correlation Heatmap
numeric_colums = Sales.select_dtypes(include=np.number)
sns.heatmap(numeric_colums.corr(), annot=True)
plt.title('Correlation Heatmap')
plt.show()