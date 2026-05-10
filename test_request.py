import requests
url = "https://www.psnacet.edu.in/academics/academics-dept.php"
header= {
    'User-Agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'
}
response = requests.get(url, headers=header)
print(response.status_code)
print(response.text)