---
needs: collections
---
Every shop, bank, hospital and website keeps its information in a ==database==. When you begin a job that has anything to do with data, one of your first questions will be "how do I get it out?", and the answer is nearly always SQL. The name stands for Structured Query Language, and many people say it like "sequel". It is about fifty years old, and it has outlived hundreds of fashions, because it is easy to read and it does its job well.

SQL is different from Python. In Python you say how something is done, step by step. In SQL you say what you would like to have, and the database works out how to get it.

## Tables

A database keeps its data in tables. Each table has columns with names, and each row describes one thing. We will use a small shop with two tables, one for the customers and one for their orders. The first box below makes the tables, and all the other boxes on this page use them. You can change every question and run it again.

```sql run
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
INSERT INTO customers VALUES
  (1, 'Leima', 'Imphal'), (2, 'Sana', 'Delhi'), (3, 'Tomba', 'Imphal'),
  (4, 'Chaoba', 'Hong Kong'), (5, 'Memcha', NULL);

CREATE TABLE orders (id INTEGER, customer_id INTEGER, day TEXT, amount INTEGER);
INSERT INTO orders VALUES
  (101, 1, '2026-01-03', 250), (102, 2, '2026-01-04', 90),
  (103, 1, '2026-01-09', 120), (104, 4, '2026-01-12', 560),
  (105, 2, '2026-02-01', 300), (106, 1, '2026-02-02', 80),
  (107, 3, '2026-02-07', 150), (108, 4, '2026-02-15', 40);

SELECT * FROM customers;
```

The last line asks for everything in the table `customers`. The star means all columns. One city is `NULL`, which is the way a database says "we don't know".

You may be asking yourself why people don't use a spreadsheet or a CSV file. For a hundred rows they could. A database can hold billions of rows and still find one of them in a few milliseconds. Hundreds of people can read and change it at the same time without spoiling each other's work. And if the power fails in the middle of a change, the database is not left half changed.

## Choosing columns and rows

After `SELECT` you list the columns that you want, and after `WHERE` you say which rows. The result can be sorted with `ORDER BY`, and `LIMIT` cuts it off after a number of rows.

```sql run
SELECT day, amount
FROM orders
WHERE amount > 100
ORDER BY amount DESC
LIMIT 3;
```

`DESC` means from large to small. The words in capitals are the words of the language itself. You could write them in small letters, but the capitals make a question easier to read.

You can join conditions with `AND` and `OR`, ask for a range with `BETWEEN 50 AND 100`, for a few values with `IN ('Delhi', 'Imphal')`, and for a pattern with `LIKE 'L%'`, where the percent sign stands for any letters.

Be careful with `NULL`. Since it means "unknown", a comparison with it gives neither yes nor no. The question `WHERE city = NULL` never finds anything, and `WHERE city <> 'Imphal'` leaves out Memcha, because the database can't know that she isn't from Imphal. You have to ask with `IS NULL` or `IS NOT NULL`.

```sql run
SELECT name, city FROM customers WHERE city <> 'Imphal';
SELECT name, city FROM customers WHERE city IS NULL;
```

## Adding things up

Usually you don't want to see single rows. You want to know how many there are, or their sum or average.

```sql run
SELECT COUNT(*) AS orders, SUM(amount) AS total, AVG(amount) AS average
FROM orders;
```

The word `AS` gives a column a new name. If you want one result for each customer, you add `GROUP BY`. The database puts the rows into piles, one pile for each customer, and does the sum in each pile.

```sql run
SELECT customer_id, COUNT(*) AS orders, SUM(amount) AS total
FROM orders
GROUP BY customer_id
HAVING SUM(amount) > 200
ORDER BY total DESC;
```

There are two words for choosing here, and people mix them up. `WHERE` throws out single rows before the piles are made. `HAVING` throws out whole piles after the sums are known. It helps to know the order in which a database thinks. First comes `FROM`, then `WHERE`, then `GROUP BY`, then `HAVING`, then `SELECT`, then `ORDER BY`, and `LIMIT` is last. It isn't the order in which we write them, and this explains why some things that look right give an error.

## Putting two tables together

The table of orders knows only the number of each customer. The names are in the other table. To get both, we use a ==join==. For each order, the database looks for the customer whose `id` is equal to the `customer_id` of the order, and glues the two rows together.

::: fig join
Each order is connected with its customer by the number. Memcha has no orders, and what happens to her depends on the kind of join.
:::

```sql run
SELECT c.name, o.day, o.amount
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id
WHERE c.city = 'Imphal'
ORDER BY o.day;
```

The letters `o` and `c` are short names for the tables, so that we can say from which one a column comes.

An ordinary `JOIN` keeps only the rows that have a partner. A customer without any orders doesn't appear at all. If you want to keep every customer, use a `LEFT JOIN`. It keeps all the rows of the first table, and where there is no partner it fills the columns with `NULL`. That gives us an easy way to find the customers who have never ordered anything.

```sql run
SELECT c.name, COUNT(o.id) AS orders
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
GROUP BY c.id
ORDER BY orders DESC;

SELECT c.name
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id
WHERE o.id IS NULL;
```

Joins can also surprise you. If a customer has three orders, that customer will appear three times in the result. If you then add up something that belongs to the customer, such as a yearly fee, you count it three times. Whenever a sum looks too large, check whether a join has multiplied your rows.

Why do we keep two tables, if we have to put them together all the time? Imagine that the name and the city were written into each order. Then Leima's city would be stored three times, and if she moved to another city, somebody would have to change all three rows and might forget one. It is safer to store each fact in one place only.

## Asking in steps

A long question becomes easier when you cut it into parts and give each part a name. The word for this is `WITH`.

```sql run
WITH totals AS (
  SELECT customer_id, SUM(amount) AS total
  FROM orders
  GROUP BY customer_id
)
SELECT c.name, t.total
FROM totals AS t
JOIN customers AS c ON c.id = t.customer_id
WHERE t.total > (SELECT AVG(total) FROM totals);
```

The first part makes a small table with the total of each customer. The second part uses it as if it were a real table, and finds the customers who spent more than the average. The question in brackets, inside the other question, is called a subquery.

## Looking at neighbouring rows

With `GROUP BY` the single rows disappear into their piles. Sometimes you want to keep every row and add something that is calculated from the rows around it, such as a running total, a rank, or the difference from the time before. A ==window function== does this, and interviewers love to ask about them.

```sql run
SELECT customer_id, day, amount,
  SUM(amount) OVER (PARTITION BY customer_id ORDER BY day) AS so_far,
  ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY amount DESC) AS place
FROM orders
ORDER BY customer_id, day;
```

`PARTITION BY customer_id` means that each customer is treated separately, and `ORDER BY` inside the brackets says in which order the rows are taken. The column `so_far` grows from order to order and starts again with each new customer. The column `place` numbers the orders of each customer from the largest to the smallest.

This gives you the answer to a question that is asked in almost every SQL interview: find the largest order of every customer. Number the rows as above, put the whole thing into a `WITH`, and keep the rows where the number is 1.

```sql run
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER
    (PARTITION BY customer_id ORDER BY amount DESC) AS place
  FROM orders
)
SELECT customer_id, day, amount FROM ranked WHERE place = 1;
```

## Why the database is so quick

If a table has a hundred million rows and you ask for one customer, does the database read all of them? It does, unless there is an ==index==. An index is like the one at the back of a book. It is a separate sorted list that tells the database where to find each value. Inside, it is a very wide and shallow tree, a relative of the one in [[trees-and-graphs]], so it finds a value among a hundred million rows with a handful of steps.

You can ask the database how it is going to answer a question. In this database you put `EXPLAIN QUERY PLAN` in front.

```sql run
EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 2;
CREATE INDEX orders_by_customer ON orders (customer_id);
EXPLAIN QUERY PLAN SELECT * FROM orders WHERE customer_id = 2;
```

The word `SCAN` means that the whole table is read, and `SEARCH` means that the index is used. You should have an index on the columns that you often search or join by. But don't put one on everything, because each index takes up space, and it has to be updated whenever a row is added.

## All or nothing

Suppose somebody moves 500 dollars from one account to another. That takes two changes. The first account loses 500 and the second gains 500. If the computer stops between the two, the money is gone. A ==transaction== prevents this. You write `BEGIN`, make your changes, and write `COMMIT`. Either all of them happen, or none of them do. If you notice a problem on the way, you write `ROLLBACK`, and everything is as it was before.

## SQL from Python

You will often send a question to a database from a Python program. There is one rule that you must never break. Do not build the question by gluing text together with something that a user typed.

```py run
import sqlite3
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE users (name TEXT, secret TEXT)")
db.execute("INSERT INTO users VALUES ('Sana', 'blue'), ('Leima', 'red')")

typed = "x' OR 'a' = 'a"

bad = f"SELECT secret FROM users WHERE name = '{typed}'"
print("glued: ", db.execute(bad).fetchall())

good = "SELECT secret FROM users WHERE name = ?"
print("passed:", db.execute(good, (typed,)).fetchall())
```

Somebody typed a very odd name. When we glued it into the question, it became a part of the question, and the database handed over the secrets of everybody. This attack is called ==SQL injection==, and it has cost companies enormous amounts of money. In the second version the question has a gap, marked with `?`, and the value is handed over separately, so it can only ever be a value. Always use this way.

::: try
For each month, find the total of all orders and the change from the month before. The function `substr(day, 1, 7)` cuts the month out of a date, and `LAG(x) OVER (ORDER BY y)` gives you the value of `x` in the row before.

```sql run
SELECT substr(day, 1, 7) AS month, amount FROM orders;
```
---
```sql run
WITH months AS (
  SELECT substr(day, 1, 7) AS month, SUM(amount) AS total
  FROM orders
  GROUP BY month
)
SELECT month, total, total - LAG(total) OVER (ORDER BY month) AS change
FROM months;
```

The first month has no month before it, so its change is `NULL`.
:::

::: quiz
Q. What is the difference between `WHERE` and `HAVING`?
+ `WHERE` chooses rows before grouping, and `HAVING` chooses groups afterwards | Yes. So a condition on a sum has to go into `HAVING`, because the sum doesn't exist before the grouping.
- `HAVING` is an older word for `WHERE` | They work at different moments. If you swap them, you get an error or a different answer.
- `WHERE` is for numbers and `HAVING` is for text | Both can be used with numbers and with text.
Q. A customer without orders should still appear in the result. Which join do you need?
+ `customers LEFT JOIN orders` | Yes. All rows of the first table are kept, and the columns of the order are filled with NULL.
- `customers JOIN orders` | An ordinary join keeps only the rows that have a partner, so this customer would vanish.
- `orders LEFT JOIN customers` | This keeps every order. A customer without orders is still missing, because the order table comes first.
Q. Why does `WHERE city = NULL` find nothing?
+ A comparison with an unknown value is never true | Yes. You need `IS NULL` to ask whether a value is missing.
- `NULL` has to be written in quotation marks | Then you would search for the text NULL, which is something else.
- Rows with missing values are not stored | They are stored like all the others. You only have to ask for them in the right way.
Q. A question on a huge table is slow. It looks for one value in the column `email`. What do you try first?
+ Make an index on `email` | Yes. Then the database can go straight to the right rows and doesn't have to read the whole table.
- Add `LIMIT 1` at the end | If there is no index, the database may still have to read most of the table before it finds the row.
- Use `GROUP BY email` | Grouping makes more work, not less.
:::
