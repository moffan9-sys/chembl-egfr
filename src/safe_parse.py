with open("data/raw/egfr_ic50.tsv") as file:
    bad = 0
    good = 0
    for line in file:
        updated_field = line.strip().split("\t")
        try:
            value = float(updated_field[2])
            good +=1
        except ValueError:
            bad +=1
            continue
print(f"The no of good lines in the file are: {good}")
print(f"The no of bad lines in the file are: {bad}")
if good + bad == 1000:
    print("Correct info")
else:
    print("Something is wrong")