SELECT Attraction, COUNT(*) visits, ROUND(AVG(Rating),2) avg_rating FROM visits GROUP BY Attraction ORDER BY visits DESC LIMIT 8;
SELECT Region, COUNT(*) visits, ROUND(AVG(Rating),2) avg_rating FROM visits GROUP BY Region ORDER BY visits DESC LIMIT 6;
SELECT VisitModeName, COUNT(*) visits, ROUND(AVG(Rating),2) avg_rating FROM visits GROUP BY VisitModeName ORDER BY visits DESC;
SELECT AttractionType, COUNT(*) visits, ROUND(AVG(Rating),2) avg_rating FROM visits GROUP BY AttractionType ORDER BY visits DESC;
SELECT Attraction, COUNT(*) visits, ROUND(AVG(Rating),2) avg_rating FROM visits GROUP BY Attraction HAVING COUNT(*)>100 ORDER BY avg_rating LIMIT 5;
SELECT VisitYear, COUNT(*) visits FROM visits GROUP BY VisitYear;
SELECT VisitMonth, COUNT(*) visits FROM visits GROUP BY VisitMonth;
