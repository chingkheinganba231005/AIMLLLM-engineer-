---
needs: numpy, sql
---
NumPy is good at tables where everything is a number. Real data is messier. One column has names, another has dates, a third has prices with a few of them missing, and somebody has written "Delhi", "delhi" and "New Delhi" for the same place. For this there is a package called pandas. People who work with data spend more of their time with it than with any model, so it pays to become quick at it.

## A table with names

The main thing in pandas is the ==DataFrame==. It is a table in which every column has a name and its own type. You usually read it from a file with `pd.read_csv("file.csv")`. Here I put the text of a small file directly into the program.

```py run
import io
import pandas as pd

text = """day,city,item,price,count
2026-01-03,Imphal,rice,60,2
2026-01-03,Delhi,rice,72,1
2026-01-04,imphal,dal,110,1
2026-01-05,Delhi,oil,,2
2026-01-05,Imphal,oil,160,1
2026-01-06,Delhi,dal,125,3
2026-01-06,Imphal,rice,60,5
"""
df = pd.read_csv(io.StringIO(text))
print(df)
```

The numbers on the left are the ==index==, which gives each row a label. The missing price is shown as `NaN`, which means "not a number".

## Look before you calculate

When you get a new table, don't start with a model. Spend some time looking at it. These lines are a good beginning.

```py run
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df.describe().round(1))
print(df["city"].value_counts())
```

With seven rows you can see everything anyway. With a million rows, these are your eyes. `dtypes` shows whether a column that should hold numbers was read as text, which happens when somebody wrote "n/a" or "12,5" in one of the rows. `isna().sum()` counts the missing values in each column. `describe()` shows the smallest and the largest value, and there you will discover the customer who is 199 years old. `value_counts()` shows that "Imphal" and "imphal" are taken for two different cities.

## Choosing columns and rows

One name in square brackets gives you a column. A list of names gives you a smaller table. A condition gives you the rows for which it is true, in the same way as the masks in NumPy.

```py run
print(df["item"].unique().tolist())
print(df[["item", "price"]].head(2))
print(df[(df["item"] == "rice") & (df["count"] > 1)])
```

Two conditions are joined with `&` for "and" and `|` for "or", and each of them needs its own brackets.

There are two more ways to choose, and it is good to know the difference. `df.loc[rows, columns]` goes by labels, and `df.iloc[rows, columns]` goes by positions. If you want to change some values, always use `loc` with the rows and the column in one pair of brackets, as in the next example.

## Cleaning

Now we repair what we found. The spelling of the cities is made the same everywhere, the day is turned from text into a real date, and the missing price gets a value.

```py run
df["city"] = df["city"].str.title()
df["day"] = pd.to_datetime(df["day"])

typical = df.groupby("item")["price"].transform("median")
df["price_was_missing"] = df["price"].isna()
df["price"] = df["price"].fillna(typical)

df["total"] = df["price"] * df["count"]
print(df[["day", "city", "item", "price", "total"]])
```

What should you do about missing values? It depends on why they are missing. If a few are missing by accident, you can fill them with something typical, such as the median of the same kind of item, as I did here. If people left the field empty for a reason, for example because they didn't want to say how much they earn, then the fact that it is empty tells you something. That is why I kept an extra column that remembers which ones were filled in. Deleting every row with a gap is the easiest solution, and often a bad one, since you may throw away half of your data, and not a random half.

## Splitting, calculating and putting together

The most useful operation in pandas is `groupby`. You know it from [[sql]]. The table is split into groups, something is calculated for each group, and the results are put together into a new table.

::: fig groupby
The rows are sorted into piles by city, each pile is added up, and one row for each city comes out.
:::

```py run
print(df.groupby("city")["total"].sum())

summary = df.groupby("city").agg(
    sales=("total", "sum"),
    orders=("total", "count"),
    largest=("total", "max"),
)
print(summary)
```

With `agg` you can calculate several things at once and give them names. In the cleaning step above I used `transform` in the place of `agg`. The difference is that `transform` gives the result back to every row of the group, so the new column has as many rows as the old table.

If you want one row for each city and one column for each item, use a pivot table.

```py run
table = df.pivot_table(index="city", columns="item",
                       values="total", aggfunc="sum", fill_value=0)
print(table)
```

## Joining tables

This also works as in SQL. `merge` looks for rows with the same key and glues them together, and `how` says what happens to rows without a partner.

```py run
people = pd.DataFrame({"city": ["Imphal", "Delhi", "Mumbai"],
                       "millions": [0.4, 34.0, 22.0]})
both = summary.reset_index().merge(people, on="city", how="left")
both["sales per million"] = (both["sales"] / both["millions"]).round(1)
print(both)
```

After every merge, compare the number of rows before and after. If it has grown, a key appeared more than once in the second table, and some of your rows have been doubled.

## Dates

Once a column holds real dates, you can take them apart. The day of the week is often a better hint for a model than the date itself, because people buy differently on Sundays.

```py run
df["weekday"] = df["day"].dt.day_name()
print(df.groupby("weekday")["total"].sum())
daily = df.set_index("day")["total"].resample("D").sum()
print(daily)
```

`resample("D")` makes one row for each day, and you can use `"W"` for weeks or `"ME"` for months. You can also calculate a moving average with `daily.rolling(7).mean()`, which smooths out the ups and downs within a week.

## Making it fast

The same rule holds as in NumPy: avoid loops. If you catch yourself writing `for i, row in df.iterrows()`, there is nearly always a better way, and it may be a hundred times faster. The method `apply` looks like a solution, but inside it is a slow Python loop as well. Use the operations that work on whole columns, the text functions behind `.str`, and `np.where(condition, a, b)` when you need an "if".

Columns with a few repeated words, such as the names of cities, take much less memory if you turn them into categories with `df["city"].astype("category")`.

## When pandas is not enough

pandas keeps the whole table in memory, and it uses only one core for most of its work. For tables of up to a few million rows this is fine. Beyond that you may want something else. A newer package called ==Polars== works in a similar way, but it uses all the cores, and it can look at your whole question first and find a quick way to answer it, like a database.

```py name:the_same_with_polars.py
import polars as pl

result = (
    pl.scan_csv("sales.csv")             # nothing is read yet
      .filter(pl.col("count") > 1)
      .group_by("city")
      .agg((pl.col("price") * pl.col("count")).sum().alias("sales"))
      .sort("sales", descending=True)
      .collect()                         # now it runs
)
```

The word `scan` means that Polars only makes a plan. When you call `collect`, it knows that it needs just three columns and only the rows with a count above one, and it doesn't read the rest from the disk. For data that doesn't fit on one machine at all, there are other tools, which we will see in [[data-pipelines]].

::: try
Use the cleaned table `df` from above. Which item brought in the most money in each city? Show one row for each city. Hint: first make the sums for each city and item, then sort them, and keep the first row of each city.

```py run
sums = df.groupby(["city", "item"])["total"].sum().reset_index()
print(sums)
```
---
```py run
sums = df.groupby(["city", "item"])["total"].sum().reset_index()
best = (sums.sort_values("total", ascending=False)
            .groupby("city").head(1))
print(best)
```

This is the same question as "the largest order of each customer" in the chapter about SQL, and it is just as popular in interviews.
:::

::: quiz
Q. A column that should hold prices has the type `object` or `str`. What is the likely reason?
+ At least one entry isn't a clean number, for example "n/a" or "1,200" | Yes. One such entry is enough to turn the whole column into text. `pd.to_numeric(..., errors="coerce")` helps you to find it.
- The prices are too large for a number | Numbers can be extremely large before that becomes a problem.
- pandas always reads numbers as text at first | It reads clean numbers as numbers straight away.
Q. What is the difference between `agg` and `transform` after a `groupby`?
+ `agg` gives one row for each group, and `transform` gives one value for each original row | Yes. So `transform` is what you need to compare each row with the average of its group.
- `agg` is for numbers and `transform` is for text | Both can be used on either.
- `transform` changes the original table | Both of them return something new and leave the table as it is.
Q. After a merge, your table has 1.2 million rows, and before it had 1 million. What happened?
+ Some keys appear more than once in the other table | Yes. Each of those rows was matched several times. Look for duplicates before you go on.
- Rows without a partner were added | This could happen with an outer join, but the first suspect is always a repeated key.
- pandas has rounded the number of rows | Rows are counted exactly.
Q. The income of many customers is missing. Which is the most careful first step?
+ Find out why it is missing, and keep a column that marks the gaps | Yes. The gap itself may carry information.
- Delete all the rows where it is missing | You may lose a large part of the data, and those customers may be different from the others.
- Fill in zeros | A zero says that the person earns nothing, and that is a claim you can't support.
:::
