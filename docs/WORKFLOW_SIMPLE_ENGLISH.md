# The whole workflow in simple English

This page explains what the project does, step by step, without jargon.

## The question

A store planner has to decide tonight how many units of each product should
be on the shelf tomorrow. Too few and customers leave empty-handed. Too many
and money sits on the shelf, or the product goes to waste. The project gives
the planner three things for every product in every store:

1. a best guess of how many units will sell tomorrow,
2. a range that tomorrow's sales should fall inside about 8 times out of 10,
3. a suggested stock level, and how many units to order after counting what is already on the shelf.

## Step 1. Get the data

There are two separate data sets and they are never mixed.

- **Made-up stores.** A small program invents two years of daily sales for 4
  stores and 6 products. It builds in the things real shops see: busier
  weekends, summer and winter products, slow growth, planned promotions, and
  random ups and downs. Because we wrote the rules, we know the true answer
  and can check the models against it. In this pretend world a shop never
  runs out, so what was sold is exactly what people wanted.
- **A real shop.** Two years of real orders from a UK online gift retailer
  (the public "Online Retail II" data set from the UCI repository). This shows
  how the method behaves on messy real data.

## Step 2. Clean the real data

Real order data has things that are not sales of a product. We remove them one
rule at a time and write down how many rows each rule removed:

- the same line appearing twice,
- cancelled orders and returns,
- stock corrections with zero or negative quantities,
- lines that are not products, such as postage and bank fees,
- lines with a price of zero.

Orders with no customer number are kept, because the goods were still sold.
Then we add up the units sold per product per day, for UK customers and for
all other countries. If a product did not sell on a day, we write a zero for
that day instead of leaving the day out. Days when the whole business was shut
(almost every Saturday, and the Christmas break) are marked as closed.

One honest warning: order records only show what was sold. If a product was
out of stock, nobody could buy it, and that missing demand is invisible. So we
call the real numbers "recorded sales", not "demand".

## Step 3. Look at the data first

Before any modelling we draw charts and write down what we see: which days are
busy, how strong the seasons are, how much the numbers jump around. For the
real shop the main finding is that a few very large wholesale orders make up a
big part of all units, so daily sales are jumpy and hard to predict.

## Step 4. Give the model only what it could really know

To predict tomorrow, the model may only use things known tonight:

- sales from yesterday and earlier (yesterday, last week, the last four weeks),
- the calendar (weekday, month, time of year),
- whether a promotion is planned for tomorrow (promotions are planned ahead),
- whether the business is closed.

It never sees tomorrow's sales. We wrote automatic tests that change the
"future" numbers and check that nothing the model sees today changes.

## Step 5. Start with simple rules

Before anything clever we try simple rules a planner might already use:

- same as the same weekday last week,
- the average of the same weekday over the last four weeks,
- a smoothed average of recent days.

Any model has to beat these to be worth using.

## Step 6. Train several models and compare them fairly

We train four models: two simple formula-style models and two tree-based
models (scikit-learn's HistGradientBoosting and LightGBM). Each has settings
to choose. We try a small number of random settings and keep the best.

The important part is how we test. We always train on the past and test on the
days after it, like real life:

- **Practice rounds.** Four rounds; in each one the model learns from
  everything before a date and is scored on the following four weeks. Settings
  and the winning model are chosen here.
- **Final exam.** The last 12 weeks are locked away. They are never used to
  choose anything. After all choices are made, the models are scored on them
  once, in three four-week blocks, retraining before each block.

## Step 7. Add a range, not only a single number

A single number is never exactly right. So we look at how wrong the model was
over the previous eight weeks and use those mistakes to draw a range around
each new forecast. Then we check whether the "8 out of 10" range really did
contain the truth about 8 times out of 10 in the final exam, overall and for
each kind of product, store and weekday.

## Step 8. Turn the forecast into a stock level

How much to stock depends on which mistake hurts more. If running out costs
three times as much as having one unit left over, it is worth stocking more
than the best guess. The rule is: stock up to the level that will be enough
`shortage cost / (shortage cost + leftover cost)` of the time. With costs 1 and
1 that is half the time; with 3 and 1 it is three days out of four.

We then replay the final exam period: each day we set the stock using the
model, see what actually sold, and add up the cost of units short and units
left over. We do the same using the simple four-week rule and compare the two
totals. The costs are our own assumptions, so this is a comparison of methods,
not a claim about money saved in a real shop. The replay also ignores things a
real shop has: leftover stock carried to the next day, delivery times and
products that expire.

## Step 9. Be honest about where it fails

We list the products and days where the model did worse than the simple rule,
break the errors down by store, product, weekday, promotion and sales volume,
and use SHAP to show which inputs the tree model relies on most.

## Step 10. Show it

A small web service answers questions like "product X in store Y on date Z,
with 4 units on the shelf and these costs: what should I order?". A dashboard
on top of it shows the chart of real sales against the forecast and its range,
the stock suggestion, the comparison of models, the error breakdowns and the
failure cases. The dashboard replays the locked final-exam period; it is not
connected to a live shop.

## Step 11. Keep it checkable

- Every training run is logged (MLflow on local disk, plus a plain text log).
- The result tables in the documents are produced by a script from the saved
  results, not typed by hand.
- Automatic tests cover the data generator, the cleaning rules, the "no
  peeking at the future" rules, the scoring maths, the stock maths and the
  web service.
