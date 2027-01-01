import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = {
    'Annual_Income': [15, 18, 20, 22, 25,
                      60, 65, 70, 75, 80,
                      30, 35, 40, 45, 50,
                      90, 95, 100, 105, 110],

    'Spending_Score': [80, 85, 90, 75, 88,
                       20, 25, 15, 30, 22,
                       50, 55, 60, 45, 52,
                       85, 90, 80, 95, 88]
}
df = pd.DataFrame(data)
print("Customer Dataset:")
print(df)

model = KMeans(n_clusters=4, random_state=42, n_init=10)
model.fit(df)
df['Cluster'] = model.labels_

print("\nCustomers After Clustering:")
print(df)

print("\nCluster Centers:")
print(model.cluster_centers_)

plt.figure(figsize=(8, 5))

plt.scatter(
    df['Annual_Income'],
    df['Spending_Score'],
    c=df['Cluster'],
    cmap='viridis',
    s=100
)

plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segmentation using K-Means')
plt.colorbar(label='Cluster')
plt.show()

new_customer = [[28, 82]]
prediction = model.predict(new_customer)

print("\nNew Customer Cluster:", prediction[0])