import sqlite3

conn = sqlite3.connect('cloud_backend/sensor_data.db')
c = conn.cursor()
c.execute('SELECT * FROM sensor_data')
rows = c.fetchall()
print('Rows:', len(rows))
if rows:
    print('Last row:', rows[-1])
conn.close()
