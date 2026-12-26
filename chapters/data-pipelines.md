---
needs: pandas, inside-the-machine
---
On your laptop, the data is a file that somebody gave you. In a company, it comes in all day long from shops, phones and machines. It lands in different places, in different forms, with mistakes in it, and every morning at six there has to be a clean table, ready for the people and the models that need it. The work of getting it there is called data engineering. As a machine learning engineer you will use what these people build, and in a small team you will build it yourself. This chapter shows you the main ideas and the names of the tools.

## Rows or columns

Let us begin with something that looks like a small detail and makes a huge difference: how a table is written into a file.

In a CSV file, the table is written row by row. To get the prices, a program has to read through everything, including the names, the dates and all the rest. Another way is to write the table column by column. All the prices are then in one place, and you can read only them and skip the rest.

::: fig layout
The same table stored in two ways. Choose what you want to know and see how much has to be read.
:::

The most common file format of this kind is called ==Parquet==. It has another advantage. The values in one column are of the same type and often repeat, so they can be packed much more tightly. I wrote a table with two million sales into both kinds of file and measured it.

| | CSV | Parquet |
|---|---|---|
| size of the file | 71 MB | 8 MB |
| reading the whole table | 0.87 s | 0.09 s |
| reading only the prices | 0.39 s | 0.009 s |

A Parquet file also remembers the type of each column, so dates stay dates. And it keeps the smallest and largest value for each block of rows. If you ask for the sales of January, blocks that contain only June are skipped without being read. Use Parquet for everything that is larger than a few megabytes, and CSV only when a person has to open the file.

Databases know the same difference. A database that runs a shop stores rows, because it usually needs everything about one order. A ==data warehouse==, such as BigQuery, Snowflake or Redshift, stores columns, because people ask it for sums over millions of rows.

## When one machine isn't enough

pandas needs the whole table in memory. Polars and a small database called DuckDB can work with files that are larger than the memory, and on one good machine they manage hundreds of gigabytes. Try that first. Many teams set up a large cluster for data that would have fitted on a laptop.

When the data really is too large, you spread it over many machines. The most common tool for this is ==Apache Spark==. Your table is cut into parts, which are called partitions, and each machine works on some of them. You write something that looks almost like pandas, and Spark works out who does what.

```py name:sales_by_city.py
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
sales = spark.read.parquet("s3://shop/sales/")

result = (sales
    .filter(F.col("day") >= "2026-01-01")
    .withColumn("total", F.col("price") * F.col("count"))
    .groupBy("city")
    .agg(F.sum("total").alias("total")))

result.write.mode("overwrite").parquet("s3://shop/by_city/")
```

Some steps are easy to share. To filter rows, or to multiply two columns, each machine can work alone on its part. These steps are cheap. Others are hard. To add up the sales of each city, all the rows of one city have to come together on the same machine, and at the beginning they are spread over all of them. So the rows must travel across the network, and this is called a ==shuffle==.

::: fig shuffle
Four machines count the sales of each city. If each machine first adds up its own rows, much less has to travel.
:::

A shuffle is nearly always the slowest part of the job. If your program takes hours, look for the shuffles and ask whether you can avoid them or make them smaller. Filter early, so that less data has to travel. Drop the columns that you don't need. If you join a huge table with a small one, tell Spark to send the small one to all the machines, which is called a broadcast join, and then the huge one can stay where it is.

There is one more problem that everyone runs into. If half of all sales are in one city, then the machine that gets this city has half of the work, and all the others wait for it. This is called ==skew==. You notice it when 199 of 200 parts are finished after two minutes and the last one takes an hour.

Spark is also lazy, like Polars. The lines above only describe a plan. Nothing happens until you ask for a result, which here is the line that writes the file. This confuses beginners, who wonder why their long program finishes in a second, and why the last line then takes an hour.

## Doing it every day

One script is not enough. In the morning, the new sales must be fetched, then cleaned, then joined with the prices, and then the report and the training data must be made. Some steps have to wait for others, some can run side by side, and if something fails at three o'clock in the night, somebody should be told.

A tool that takes care of this is called an orchestrator, and the best known is ==Apache Airflow==. You describe the steps and what each of them has to wait for. This is a graph with arrows and without circles, and you know the right order for it from [[trees-and-graphs]]. In this field it is called a ==DAG==, for directed acyclic graph.

```py name:daily_sales.py
from airflow.sdk import dag, task
import pendulum

@dag(schedule="0 6 * * *",                 # every day at six
     start_date=pendulum.datetime(2026, 1, 1), catchup=False)
def daily_sales():

    @task(retries=3)
    def fetch(ds=None):                    # ds is the day, as text
        ...
        return f"raw/{ds}.parquet"

    @task
    def clean(path):
        ...
        return path.replace("raw", "clean")

    @task
    def report(path): ...

    @task
    def training_data(path): ...

    good = clean(fetch())
    report(good)
    training_data(good)

daily_sales()
```

::: fig dag
One night in the life of a pipeline. Press Next to let the time pass.
:::

## Making it safe to run again

The most important habit in this work has an ugly name. A step is ==idempotent== if running it twice does no more harm than running it once. Things fail in the night, and they will be started again, by the program or by a sleepy person. If your step adds rows to the end of a table, a second run will add them twice, and the sales of that day will be double. If your step replaces the data for that day, a second run changes nothing.

So write each step for a certain day, and let it overwrite exactly that day. This also solves another problem. If you find a mistake in the cleaning step, you can run it again for the last 90 days, one after another. This is called a backfill.

Keep the raw data as well, exactly as it came in, and never change it. All the other tables can be made again from it. If you clean the data in place and later find out that the cleaning was wrong, the truth is lost.

## Checking the data

A program that breaks is easy to deal with, because everybody sees it. It is worse when the program runs and the data is wrong. One day a shop sends the prices in cents and not in dollars, and nobody notices for three weeks, while a model is trained on them every night.

So test the data as you test your code. After each step, ask a few simple questions. Is the number of rows about the same as yesterday? Are there missing values where there should be none? Are all the prices between 0 and 10,000? Does every order belong to a customer who exists? If the answer is no, stop the pipeline and send a message. Yesterday's good table is better than today's wrong one. There are packages for this, such as Great Expectations and Pandera, but a few lines of SQL will also do.

## When you can't wait until tomorrow

What we have described is called ==batch processing==. The work is done in one go, at a fixed time. Some things can't wait. A payment must be checked for fraud before the customer has put the card away. For this there is ==stream processing==, where each event is handled as it arrives. The events travel through something like a very long conveyor belt, from which many programs can read, and the most common one is called ==Kafka==. We will come back to it in [[databases-and-queues]].

Streaming is harder to build and harder to repair. Before you agree to it, ask what would be lost if the result came ten minutes later. Very often the honest answer is "nothing".

::: try
A nightly step reads the orders of the day and adds the total of each customer to a table: `UPDATE customers SET total = total + new_orders`. One night the step fails halfway, and the program starts it again. What goes wrong? How would you change the step so that it can be run any number of times?
---
The customers who had already been updated before the failure get their orders added a second time. To make the step safe, don't add to the old total. Keep all the orders in a table with one part for each day, replace the part for this day, and then calculate the totals again from all the orders. Another way is to store the totals for each day and each customer, and to overwrite the rows of this day. In both cases a second run gives the same result as the first.
:::

::: quiz
Q. You need the average of one column out of 200, from a huge table. Which file is better?
+ Parquet, because it can read this one column alone | Yes. In a CSV file, all 200 columns have to be read to get at one of them.
- CSV, because it is simpler | It is simpler, and here it would read about 200 times as much as you need.
- It makes no difference | It makes a very large difference, as the table in this chapter shows.
Q. What is a shuffle in Spark?
+ Rows are sent between the machines so that those that belong together meet | Yes. This is needed for grouping and joining, and it is usually the slowest part.
- The rows are put into a random order before training | This is what the word means when you train a model. In Spark it means something else.
- The work is given to other machines when one of them fails | Spark does this too, but it isn't called a shuffle.
Q. A step can be run twice without doing any harm. What is it called?
+ Idempotent | Yes. It is the property that lets you sleep at night.
- Lazy | Lazy means that the work is only done when a result is needed.
- Skewed | Skew means that one machine has much more work than the others.
Q. Yesterday the table had two million rows, and today it has 40. The program ran without an error. What should have happened?
+ A check of the data should have stopped the pipeline | Yes. A sudden change in the number of rows is one of the easiest things to test.
- Nothing, since there was no error | The program did what it was told. The data was still wrong, and everything after it will be wrong as well.
- The program should have been started again until there were enough rows | If the source sent only 40 rows, running it again brings nothing new. Somebody has to look at it.
:::
