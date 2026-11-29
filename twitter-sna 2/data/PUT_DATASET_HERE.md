# Put the dataset in this folder

Save (or symlink) your tweets file here as:

    data/tweets.jsonl

One JSON object per line, same schema as the assignment PDF:

    {"tid":"...","author_id":"...","author_screen_name":"JK_Dubey_",
     "tweet_text":"RT @myogiadityanath: ...","lang":"hi",
     "datetime":"2021-03-22T10:46:13.000Z","location":"Madhya Pradesh, India"}

Only `author_screen_name` and `tweet_text` are used.

Then run, from the project root:

    python run.py

If the file lives elsewhere (it is big, so it probably does), skip the copy:

    python run.py --input /full/path/to/tweets.jsonl

On Linux/macOS a symlink also works:

    ln -s /full/path/to/tweets.jsonl data/tweets.jsonl



