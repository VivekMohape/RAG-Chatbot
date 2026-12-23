import sqlite3
from time import perf_counter


def _quote(identifier):
    """Quote a SQL identifier, since columns such as "Customer ID" contain spaces."""
    return '"' + identifier.replace('"', '""') + '"'


def retrieve_rows(columns, db_path, table_name):
    start = perf_counter()
    conn = sqlite3.connect(db_path)
    column_list = ", ".join(_quote(column) for column in columns)
    query = f"SELECT {column_list} FROM {_quote(table_name)} LIMIT 200"
    rows = conn.execute(query).fetchall()
    conn.close()
    return rows, (perf_counter() - start) * 1000
