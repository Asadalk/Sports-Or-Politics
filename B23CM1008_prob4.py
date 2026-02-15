import os  # file system utilities
import sys  # CLI arguments and exit
import re  # regex for preprocessing
from typing import List, Tuple  # type hints for lists/tuples

# Sports vs Politics classifier comparison  # context for this script
# Features: Bag-of-Words, TF-IDF, N-grams  # feature spaces used
# Models: MultinomialNB, LogisticRegression, LinearSVM  # classifiers compared


def read_file(path: str) -> str:
	try:  # attempt to open and read file
		with open(path, 'r', encoding='utf-8') as f:  # UTF-8 read
			return f.read()  # return full text
	except Exception:  # on any error
		return ""  # return empty string


def load_split(dataset_root: str, split: str) -> Tuple[List[str], List[int]]:
	"""Load texts and labels from dataset_root/{split}/sports|politics/*.txt"""  # docstring
	split_dir = os.path.join(dataset_root, split)  # split folder path
	sports_dir = os.path.join(split_dir, 'sports')  # sports subfolder
	politics_dir = os.path.join(split_dir, 'politics')  # politics subfolder
	X: List[str] = []  # list of documents
	y: List[int] = []  # 1=Sports, 0=Politics  # labels list
	for d, label in [(sports_dir, 1), (politics_dir, 0)]:  # iterate folders with label
		if not os.path.isdir(d):  # skip if missing
			continue  # proceed to next
		for name in sorted(os.listdir(d)):  # iterate files deterministically
			if not name.lower().endswith('.txt'):  # only .txt files
				continue  # skip non-text
			text = read_file(os.path.join(d, name))  # read file content
			if text:  # if non-empty
				X.append(text)  # add document
				y.append(label)  # add label
	return X, y  # return docs and labels


def basic_preprocessor(text: str) -> str:
	# Lowercase, remove punctuation, collapse whitespace  # preprocessing steps
	t = text.lower()  # lowercase text
	t = re.sub(r"[^a-z0-9\s]", " ", t)  # replace non-alnum with spaces
	t = re.sub(r"\s+", " ", t).strip()  # normalize spaces and trim
	return t  # return cleaned text


def evaluate_all(X_train, y_train, X_test, y_test):  # train/test across features and models
	from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # vectorizers
	from sklearn.naive_bayes import MultinomialNB  # NB classifier
	from sklearn.linear_model import LogisticRegression  # LR classifier
	from sklearn.svm import LinearSVC  # linear SVM
	from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # metrics

	feature_spaces = [  # define three feature spaces
		("BoW", CountVectorizer(preprocessor=basic_preprocessor, stop_words='english', ngram_range=(1, 1), min_df=2)),  # unigrams
		("TFIDF", TfidfVectorizer(preprocessor=basic_preprocessor, stop_words='english', ngram_range=(1, 1), min_df=2)),  # TF-IDF
		("NGrams", CountVectorizer(preprocessor=basic_preprocessor, stop_words='english', ngram_range=(1, 2), min_df=2)),  # uni+bi-grams
	]

	models = [  # define three models
		("MultinomialNB", MultinomialNB()),  # naive Bayes
		("LogReg", LogisticRegression(max_iter=1000)),  # logistic regression
		("LinearSVM", LinearSVC(max_iter=10000)),  # linear SVM with more iterations
	]

	results = []  # collect results
	for f_name, vec in feature_spaces:  # loop over features
		Xtr = vec.fit_transform(X_train)  # fit on train and transform
		Xte = vec.transform(X_test)  # transform test
		for m_name, clf in models:  # loop over models
			clf.fit(Xtr, y_train)  # train classifier
			y_pred = clf.predict(Xte)  # predict on test
			acc = accuracy_score(y_test, y_pred)  # accuracy
			prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')  # PRF metrics
			results.append((f_name, m_name, acc, prec, rec, f1))  # store row
	return results  # return all results


def main():  # entry point
	base = os.path.dirname(__file__)  # script directory
	dataset_root = os.path.join(base, 'dataset')  # default dataset path
	# Allow override via CLI: python B23CM1008_prob4.py [dataset_root]  # CLI override note
	if len(sys.argv) >= 2:  # if dataset path provided
		dataset_root = sys.argv[1]  # use provided path

	X_train, y_train = load_split(dataset_root, 'train')  # load training split
	X_test, y_test = load_split(dataset_root, 'test')  # load test split
	if not X_train or not X_test:  # validate presence of data
		print(f"Dataset not found or empty at {dataset_root}/train and /test")  # error message
		print("Expected structure: dataset/train/sports, dataset/train/politics, dataset/test/sports, dataset/test/politics")  # guidance
		sys.exit(1)  # exit with error

	results = evaluate_all(X_train, y_train, X_test, y_test)  # run evaluation
	# Pretty formatting with fixed-width columns  # table formatting info
	header = (  # construct header string
		f"{'Feature':<8} {'Model':<14} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>6}"
	)
	sep = '-' * len(header)  # separator line
	print(header)  # print header
	print(sep)  # print separator
	for f_name, m_name, acc, prec, rec, f1 in results:  # iterate result rows
		row = f"{f_name:<8} {m_name:<14} {acc:>9.3f} {prec:>10.3f} {rec:>8.3f} {f1:>6.3f}"  # format row
		print(row)  # print row


if __name__ == '__main__':  # run when executed as script
	main()  # call main
