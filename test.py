
hi = 'test'


with open('text.txt', 'r', encoding='utf-8') as file:




    hi = (file.read())

    print(hi[0])





with open('text.txt', 'w', encoding='utf-8') as file:
    file.write(str(hi))