import pandas as pd
from sklearn.preprocessing import LabelEncoder




def preprocess_data():
df = pd.read_csv('data/raw/Credit_card.csv')


df['Age'] = df['Birthday_count'] // 365
df = df.dropna(subset=['Annual_income', 'GENDER', 'Birthday_count'])
df = df.drop([
'Mobile_phone','Work_Phone','Phone','EMAIL_ID',
'Type_Occupation','Birthday_count'
], axis=1)


df['Employment_Status'] = df['Employed_days'].apply(lambda x: 1 if x < 0 else 0)
df = df.drop('Employed_days', axis=1)


le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
df[col] = le.fit_transform(df[col])


labels = pd.read_csv('data/raw/Credit_card_label.csv')
merged = df.merge(labels, on='Ind_ID', how='inner')


return merged