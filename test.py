
def helloMethod():
    print("world")

def mymath(a,b)-> int:
    return a+b

if __name__=="__main__":
    print("hello")
    # call a method say hello from there 
    helloMethod()
    #call a method which accepts something and returns something 
    ans = mymath(2,4)
    print("The ans is ",ans)
    # lets loop 5 times 
    for i in range(5):
        print("Iam in a loop",i)