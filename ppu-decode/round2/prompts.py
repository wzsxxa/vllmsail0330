"""Public, self-contained greedy decode prompts. No user data is needed."""
LONG = [
    "请用中文给刚学 Python 的同事写一篇至少八百字的教程，解释生成器如何节省内存，展示两个可以直接运行的例子，并逐行解释。",
    "Write a tutorial of at least 650 words on implementing a bounded queue with Python's standard library. Include a runnable producer-consumer example, edge cases and tests.",
    "写一篇至少八百字的科普文章，解释为什么月球总是以同一面朝向地球。区分自转和公转，给出可以在教室里完成的演示。",
    "Produce a complete Python module and its unit tests to parse a CSV inventory, sum quantities by product, sort the result, and report malformed rows. Include detailed comments.",
    "我准备给新同事介绍数据库事务和隔离级别。请写一篇至少八百字的中文讲稿，有一个银行转账的例子和一张对比表。",
    "Explain to a curious student how a CPU cache works in at least 700 words. Walk through a concrete sequence of memory accesses, hits, misses and evictions.",
    "用中文写一份详细的三天徒步计划，按早中晚安排活动，分条列出准备工作、替代路线、环保注意事项和物品清单，至少八百字。",
    "Write a 700-word science fiction short story about a librarian on an orbital station who discovers a handwritten map. Use dialogue and a surprising ending.",
]

# Accept only the exact short answer after removing surrounding whitespace.
SHORT = [
    ("计算 137 加 286 再减 49。只输出十进制整数。", "374"),
    ("What is the sum of the integers from 1 to 50 inclusive? Reply with only the integer.", "1275"),
    ("甲比乙多8本书，两人共52本。乙有几本？只输出阿拉伯数字。", "22"),
    ("A train covers 150 km in 2.5 hours. Reply with only its speed in km/h as an integer.", "60"),
    ("字符串 abcdefghijkl 从下标2开始到下标8之前，步长2，Python切片的结果是什么？仅输出结果，不要引号。", "ceg"),
    ("In Python, what does sum(x*x for x in range(6) if x % 2) return? Only the integer.", "35"),
    ("从文本‘项目编号 AZ-3087，负责人陈林，状态未开始’提取项目编号，只输出原编号。", "AZ-3087"),
    ("Extract the delivery code from 'order 8945, delivery code QW7-31, city Lima'. Output the code only.", "QW7-31"),
    ("按从小到大排序 41,9,18,7,23。只返回英文逗号分隔的结果，不加空格。", "7,9,18,23,41"),
    ("Return only the greatest common divisor of 84 and 126 as digits.", "42"),
    ("将十进制数字 45 转为二进制。只输出二进制数字，不需要前缀。", "101101"),
    ("Which is larger, 3.09 or 3.1? Output only the larger number as written.", "3.1"),
    ("如果今天星期四，过17天是星期几？仅用‘星期几’的格式回答。", "星期日"),
    ("Name the chemical element with symbol Fe. Output only its English name in lowercase.", "iron"),
    ("在有序数组 [2,4,5,11,23,30] 中，11 的下标是多少？从0开始计数，只返回数字。", "3"),
    ("Output only the reversed string of 'orchid' without quotes.", "dihcro"),
]
