import cv2
import cv2.data
modelPath = cv2.data.haarcascades +"haarcascade_frontalface_default.xml"
model = cv2.CascadeClassifier(modelPath)


image = cv2.imread("C:/Users/HP/Documents/Projects/Face detection/group3.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)



faces = model.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=8,
    minSize=(30, 30)
)

for face in faces:
    x,y,w,h = face
    image = cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),3)
cv2.imshow("Faces",image)
cv2.waitKey(0)
